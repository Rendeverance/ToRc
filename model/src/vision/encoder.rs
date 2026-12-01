//! encoder.rs - the vision tower: patches in, language-model embeddings out.
//!
//! The graph is the one the projector file describes: a 3D patch convolution (held as its two 2D halves, summed for a
//! still image), the learned position table resized to the picture, `n_layer` pre-LayerNorm blocks of fused QKV,
//! 4-section vision RoPE, attention over every patch, up/GELU/down, a final LayerNorm, and the merger, which folds
//! each merge x merge block of patches into one row of the language model's width.
//!
//! Patches are visited in block order rather than raster order: the four patches of a block stand next to each other
//! in the token list, so the merger's fold is a reshape and the post-LayerNorm is a flat pass. RoPE and the position
//! table follow each patch to its own place, which is why the order is free - attention sees one picture either way.
//!
//! Every product is `moe`'s dense path: Q8_0 rows against Q8_0 vectors, dealt out by rows over the pool. Dealing by
//! rows and never across a sum is what keeps the bits the same at any thread count, as they are in the language model.

use kernels::{Q8, Q8m, QK, ops as kops};

use super::mmproj::{Lin, Tower, Vhparams};
use crate::moe::apply_group_multi;
use crate::pool::{self, SyncPtr};

/// One picture's worth of embeddings, in the order the language model reads them.
pub struct Encoded {
    /// the merged grid: nx columns and ny rows, one row of `emb` a cell
    pub nx: usize,
    pub ny: usize,
    /// nx * ny rows of the language model's hidden size
    pub emb: Vec<f32>,
}

/// A picture has to be a whole number of patches, and of patches times the merger's side, so the blocks are whole.
pub fn fits(t: &Tower, w: usize, h: usize) -> bool {
    let s = t.hp.patch * t.hp.merge;
    w != 0 && h != 0 && w.is_multiple_of(s) && h.is_multiple_of(s)
}

/// The language-model tokens a picture of this size costs: one per merged block.
pub fn tokens_for(t: &Tower, w: usize, h: usize) -> usize {
    if !fits(t, w, h) {
        return 0;
    }
    (w / t.hp.patch / t.hp.merge) * (h / t.hp.patch / t.hp.merge)
}

/// Tokens a product takes at a time. Enough vectors for the wide kernels to pay for their packing, few enough that
/// the quantised vectors and the rows of output stay close.
const NV: usize = 256;

/// The most language-model tokens one picture may cost the prompt: 1024 of the merger's blocks. A file can declare a
/// large enough picture to want far more than that, and each token is a row of the tower's feed-forward and a row of
/// the prompt: without a ceiling here, one upload decides how many minutes a server spends and how much it holds.
const MAX_TOKENS: usize = 1024;

/// The size the tower takes a picture at: inside the file's own pixel bounds and under [MAX_TOKENS], and a whole
/// number of merger blocks. The same rule the reference implementation uses for these towers (its smart_resize):
/// scale down past the ceiling, scale up below the floor. The rounding at the end differs from the reference on
/// purpose: the reference rounds each side to the nearest block of `patch * merge` pixels, this rounds every side
/// up to one. Rounding up never drops content the upload declared, and the MAX_TOKENS shrink before it keeps the
/// ceiling honest even for the side that gained a block. A size under one whole block is grown to one.
pub fn fit(hp: &Vhparams, w: usize, h: usize) -> (usize, usize) {
    let f = hp.patch * hp.merge;
    // a declared size can be large enough that its pixel count does not fit a usize: saturating, never wrapping
    let want = (w as u64).saturating_mul(h as u64);
    let max_px = if hp.max_px == 0 { 4096 * f * f } else { hp.max_px };
    let min_px = hp.min_px.max(f * f);
    let mut tw = w;
    let mut th = h;
    // the tower's own ceiling, then this engine's: whichever leaves the smaller picture
    if want > max_px as u64 {
        let s = (max_px as f64 / want as f64).sqrt();
        tw = ((tw as f64 * s) as usize).max(f);
        th = ((th as f64 * s) as usize).max(f);
    }
    if want > (MAX_TOKENS * f * f) as u64 {
        let s = ((MAX_TOKENS * f * f) as f64 / want as f64).sqrt();
        tw = (tw as f64 * s) as usize;
        th = (th as f64 * s) as usize;
    }
    if (tw as u64) * (th as u64) < min_px as u64 {
        let s = (min_px as f64 / ((tw as u64 * th as u64) as f64)).sqrt();
        tw = (tw as f64 * s).ceil() as usize;
        th = (th as f64 * s).ceil() as usize;
    }
    (tw.div_ceil(f).max(1) * f, th.div_ceil(f).max(1) * f)
}

impl Tower {
    /// The bytes of a JPEG or a PNG to the rows the language model reads: decode, choose the size, resize, normalise,
    /// run the tower. `Encoded` carries the grid the rows sit on (`nx` by `ny`), which is what the prompt's image
    /// placeholders are expanded to and what the rope planes are read from.
    pub fn picture(&self, bytes: &[u8]) -> Result<Encoded, String> {
        let img = super::pixel::decode(bytes)?;
        let (tw, th) = fit(&self.hp, img.w, img.h);
        let img = img.resize(tw, th, super::pixel::Resize::Bicubic);
        let mut px = vec![0.0f32; 3 * tw * th];
        img.normalize_into(self.hp.mean, self.hp.std, &mut px);
        self.encode(&px, tw, th)
    }

    /// Encodes a picture. `px` is its pixels planar and normalised: channel c of pixel (x, y) at
    /// `c * h * w + y * w + x`, each sample already `(v / 255 - mean) / std`.
    pub fn encode(&self, px: &[f32], w: usize, h: usize) -> Result<Encoded, String> {
        self.encode_watch(px, w, h, &mut |_, _| {})
    }

    /// encode, naming every stage's rows to `seen` as they are finished: what torc-vit compares against the
    /// reference implementation's per-node dumps. An empty closure costs nothing measurable.
    pub fn encode_watch(
        &self,
        px: &[f32],
        w: usize,
        h: usize,
        seen: &mut dyn FnMut(&str, &[f32]),
    ) -> Result<Encoded, String> {
        let hp = &self.hp;
        if !fits(self, w, h) {
            return Err(format!(
                "a {w}x{h} picture is not a whole number of {}-pixel patches times {}",
                hp.patch, hp.merge
            ));
        }
        if px.len() != 3 * w * h {
            return Err(format!("expected {} samples, got {}", 3 * w * h, px.len()));
        }
        let (pw, ph) = (w / hp.patch, h / hp.patch);
        let (nx, ny) = (pw / hp.merge, ph / hp.merge);
        let (n, ntok) = (hp.n_embd, pw * ph);
        let gelu = if hp.gelu_erf { gelu_erf } else { gelu_tanh };

        // The status page's progress for this picture, from here: the grid is what makes the numbers real (the patch
        // rows the tower runs over and the language-model tokens the picture will cost the prompt), and the steps
        // counted are the products a waiter would wait through - the patch embedding, every block, the two merger
        // products. They are progress and never a rate, the same rule the language model's layer count follows.
        crate::status::vision_begin(ntok, nx * ny, self.blk.len() + 3);

        // where each token's patch sits, in block order
        let (tx, ty) = patch_order(pw, ph, hp.merge);

        // 1. patches through the convolution, then their bias and their place in the learned position table
        let cp = 3 * hp.patch * hp.patch;
        let mut pix = vec![0.0f32; ntok * cp];
        for t in 0..ntok {
            let (x0, y0) = (tx[t] as usize * hp.patch, ty[t] as usize * hp.patch);
            fill_patch(px, w, h, x0, y0, hp.patch, &mut pix[t * cp..(t + 1) * cp]);
        }
        let mut xs = vec![0.0f32; ntok * n];
        self.product(&self.conv, &pix, cp, ntok, &mut xs);
        seen("patch", &xs);
        let pos = self.pos_table(pw, ph);
        for t in 0..ntok {
            let p = (ty[t] as usize * pw + tx[t] as usize) * n;
            for f in 0..n {
                xs[t * n + f] += self.conv_b[f] + pos[p + f];
            }
        }
        seen("inp", &xs);
        crate::status::vision_layer();

        // 2. the blocks
        let d = n / hp.n_head;
        let (rc, rs) = rope_tables(&tx, &ty, d);
        let mut xn = vec![0.0f32; ntok * n];
        let mut qkv = vec![0.0f32; ntok * 3 * n];
        let mut y = vec![0.0f32; ntok * n.max(hp.n_ff)];
        for (li, b) in self.blk.iter().enumerate() {
            // LayerNorm 1, then QKV as one product; the bias goes on with the rope
            norm_rows(&xs, &mut xn, n, &b.ln1_w, &b.ln1_b, hp.eps, ntok);
            self.product(&b.qkv, &xn, n, ntok, &mut qkv);
            // SAFETY: task t writes the row t * 3n .. (t + 1) * 3n and no other task touches those elements
            let qp = SyncPtr::new(&mut qkv);
            pool::par_for(ntok, &|t| {
                let row = unsafe { qp.slice(t * 3 * n, 3 * n) };
                for (i, &v) in b.qkv_b.iter().enumerate() {
                    row[i] += v;
                }
                rope_row(&mut row[..2 * n], n, d, &rc[t * (d / 2)..], &rs[t * (d / 2)..]);
            });
            // attention over every patch, into the same buffer the norms use
            seen(&format!("blk.{li}.qkv"), &qkv);
            attention(&qkv, &mut xn, n, d, hp.n_head, ntok);
            seen(&format!("blk.{li}.attn"), &xn);
            self.product(&b.out, &xn, n, ntok, &mut y[..ntok * n]);
            add_res(&mut xs, &y[..ntok * n], &b.out_b, n, ntok);
            seen(&format!("blk.{li}.res1"), &xs);
            // LayerNorm 2, then up, gelu, down
            norm_rows(&xs, &mut xn, n, &b.ln2_w, &b.ln2_b, hp.eps, ntok);
            seen(&format!("blk.{li}.ln2"), &xn);
            self.product(&b.up, &xn, n, ntok, &mut y);
            seen(&format!("blk.{li}.up"), &y[..ntok * hp.n_ff]);
            activate(&mut y[..ntok * hp.n_ff], &b.up_b, hp.n_ff, gelu);
            seen(&format!("blk.{li}.gelu"), &y[..ntok * hp.n_ff]);
            self.product(&b.down, &y[..ntok * hp.n_ff], hp.n_ff, ntok, &mut xn);
            seen(&format!("blk.{li}.down"), &xn);
            add_res(&mut xs, &xn, &b.down_b, n, ntok);
            seen(&format!("blk.{li}.res2"), &xs);
            crate::status::vision_layer();
        }

        // 3. the last LayerNorm, and four patches become one row: the copy below is the fold, because a block's four
        // patches are four rows of n standing next to each other
        let m4 = n * hp.merge * hp.merge;
        let mut mm = vec![0.0f32; ntok * n];
        norm_rows(&xs, &mut mm, n, &self.post_w, &self.post_b, hp.eps, ntok);
        seen("post_ln", &mm);
        let nmer = nx * ny;
        let mut m2 = vec![0.0f32; nmer * m4];
        self.product(&self.mm0, &mm, m4, nmer, &mut m2);
        activate(&mut m2, &self.mm0_b, m4, gelu);
        seen("mm0", &m2);
        crate::status::vision_layer();
        let mut emb = vec![0.0f32; nmer * hp.proj];
        self.product(&self.mm1, &m2, m4, nmer, &mut emb);
        add_bias(&mut emb, &self.mm1_b, hp.proj);
        seen("emb", &emb);
        crate::status::vision_layer();
        Ok(Encoded { nx, ny, emb })
    }

    /// `ntok` rows of `cols_in` against one matrix. The rows are quantised in chunks of NV; each chunk is one call,
    /// so its vectors are multiplied as a group and the rows of the matrix are split over the pool inside it.
    fn product(&self, m: &Lin, src: &[f32], cols_in: usize, ntok: usize, dst: &mut [f32]) {
        assert!(dst.len() >= ntok * m.rows, "an output for a product is too short");
        assert!(cols_in <= m.cols && m.cols == cols_in.div_ceil(QK) * QK, "a product's columns and its input disagree");
        let nb = m.cols / QK;
        let mut q = Q8::new(NV * nb);
        for t0 in (0..ntok).step_by(NV) {
            let nv = NV.min(ntok - t0);
            // SAFETY: task v writes the blocks v * nb .. (v + 1) * nb of this chunk and no other task touches them
            let kp = SyncPtr::new(q.k.as_mut_slice());
            let gp = SyncPtr::new(q.g.as_mut_slice());
            pool::par_for(nv, &|v| {
                let a = (t0 + v) * cols_in;
                let mut xr = vec![0.0f32; m.cols];
                xr[..cols_in].copy_from_slice(&src[a..a + cols_in]);
                let mut blk = Q8m { k: unsafe { kp.slice(v * nb, nb) }, g: unsafe { gp.slice(v * nb, nb) } };
                kops::q8k_quantize(&xr, blk.sub(0..nb));
            });
            let mut jobs = [(m.mat(), &mut dst[t0 * m.rows..(t0 + nv) * m.rows])];
            apply_group_multi(&mut jobs, q.view().sub(0..nv * nb), nv);
        }
    }

    /// The learned position table, resized from its own grid to the patch grid: bilinear, with the corners kept where
    /// they are, which is what the reference implementations do for a picture of another size.
    fn pos_table(&self, pw: usize, ph: usize) -> Vec<f32> {
        let (n, s) = (self.hp.n_embd, self.hp.pos_side);
        if s == pw && s == ph {
            return self.pos.clone();
        }
        let fx = ratio(pw, s);
        let fy = ratio(ph, s);
        let mut out = vec![0.0f32; pw * ph * n];
        for y in 0..ph {
            let sy = y as f32 * fy;
            let y0 = (sy.floor() as usize).min(s - 1);
            let y1 = (y0 + 1).min(s - 1);
            let dy = sy - y0 as f32;
            for x in 0..pw {
                let sx = x as f32 * fx;
                let x0 = (sx.floor() as usize).min(s - 1);
                let x1 = (x0 + 1).min(s - 1);
                let dx = sx - x0 as f32;
                let (a, b, c, d) = ((x0 + s * y0) * n, (x1 + s * y0) * n, (x0 + s * y1) * n, (x1 + s * y1) * n);
                let o = (x + pw * y) * n;
                for f in 0..n {
                    let top = self.pos[a + f] * (1.0 - dx) + self.pos[b + f] * dx;
                    let bot = self.pos[c + f] * (1.0 - dx) + self.pos[d + f] * dx;
                    out[o + f] = top * (1.0 - dy) + bot * dy;
                }
            }
        }
        out
    }
}

/// The step in the table's coordinates that takes one step in the picture's coordinates, corners included: the
/// table's last entry has to land on the picture's last one.
fn ratio(d: usize, s: usize) -> f32 {
    if d > 1 && s > 1 { (s - 1) as f32 / (d - 1) as f32 } else { 1.0 }
}

/// The patch of each token, in block order: whole merge x merge blocks left to right and top to bottom, and inside a
/// block the patches in row order.
pub fn patch_order(pw: usize, ph: usize, merge: usize) -> (Vec<u32>, Vec<u32>) {
    let mut tx = Vec::with_capacity(pw * ph);
    let mut ty = Vec::with_capacity(pw * ph);
    for by in 0..ph / merge {
        for bx in 0..pw / merge {
            for dy in 0..merge {
                for dx in 0..merge {
                    tx.push((bx * merge + dx) as u32);
                    ty.push((by * merge + dy) as u32);
                }
            }
        }
    }
    (tx, ty)
}

/// `ntok` rows of `width`: the bias goes on every row.
fn add_bias(rows: &mut [f32], bias: &[f32], width: usize) {
    assert_eq!(bias.len(), width, "a bias row and the matrix it follows disagree");
    assert_eq!(rows.len() % width, 0, "a batch of rows is not a whole number of rows");
    // SAFETY: a task writes the row t * width .. t * width + width and no other task touches those elements
    let rp = SyncPtr::new(rows);
    pool::par_for(rows.len() / width, &|t| {
        let row = unsafe { rp.slice(t * width, width) };
        for (v, &bi) in row.iter_mut().zip(bias) {
            *v += bi;
        }
    });
}

/// `ntok` rows of `width`: the bias goes on every row, then the activation. The bias is one row long, so it repeats
/// for every row of the batch.
fn activate(rows: &mut [f32], bias: &[f32], width: usize, act: fn(f32) -> f32) {
    assert_eq!(bias.len(), width, "a bias row and the matrix it follows disagree");
    assert_eq!(rows.len() % width, 0, "a batch of rows is not a whole number of rows");
    // SAFETY: a task writes the row t * width .. t * width + width and no other task touches those elements
    let rp = SyncPtr::new(rows);
    pool::par_for(rows.len() / width, &|t| {
        let row = unsafe { rp.slice(t * width, width) };
        for (v, &bi) in row.iter_mut().zip(bias) {
            *v = act(*v + bi);
        }
    });
}

/// One patch's pixels, in the order the convolution's columns are stored: x fastest, then the row, then the channel.
fn fill_patch(px: &[f32], w: usize, h: usize, x0: usize, y0: usize, p: usize, out: &mut [f32]) {
    let mut k = 0usize;
    for c in 0..3 {
        let base = c * w * h;
        for i in 0..p {
            let row = base + (y0 + i) * w + x0;
            out[k..k + p].copy_from_slice(&px[row..row + p]);
            k += p;
        }
    }
    debug_assert_eq!(k, out.len());
}

/// LayerNorm over `ntok` rows of `n`: mean and variance of all n, biased, then the scale and shift. One row per task:
/// the sums inside a row keep their order, so dealing the rows out does not move a bit.
fn norm_rows(src: &[f32], dst: &mut [f32], n: usize, w: &[f32], b: &[f32], eps: f32, ntok: usize) {
    // SAFETY: a task writes the row t * n .. t * n + n and no other task touches those elements
    let dp = SyncPtr::new(dst);
    pool::par_for(ntok, &|t| {
        let a = t * n;
        let src = &src[a..a + n];
        let mean = src.iter().sum::<f32>() / n as f32;
        let var = src.iter().map(|v| (*v - mean) * (*v - mean)).sum::<f32>() / n as f32;
        let inv = 1.0 / (var + eps).sqrt();
        let dst = unsafe { dp.slice(a, n) };
        for f in 0..n {
            dst[f] = (src[f] - mean) * inv * w[f] + b[f];
        }
    });
}

/// Rows of a product plus the bias that goes with them, back into the residual.
fn add_res(xs: &mut [f32], y: &[f32], bias: &[f32], n: usize, ntok: usize) {
    // SAFETY: a task writes the row t * n .. t * n + n and no other task touches those elements
    let xp = SyncPtr::new(xs);
    pool::par_for(ntok, &|t| {
        let a = t * n;
        let xs = unsafe { xp.slice(a, n) };
        for f in 0..n {
            xs[f] += y[a + f] + bias[f];
        }
    });
}

/// Cosine and sine per token for the vision RoPE. Half the head's pairs follow the patch's row and half its column,
/// and each of the two runs starts again at the lowest frequency (ggml's vision rope, where all four sections are
/// asked for a quarter of the head and two of them are empty). Pairs are (i, i + d/2).
fn rope_tables(tx: &[u32], ty: &[u32], d: usize) -> (Vec<f32>, Vec<f32>) {
    let half = d / 2;
    let sect = half / 2;
    let scale = 10000.0f32.powf(-2.0 / half as f32);
    let mut rc = vec![0.0f32; tx.len() * half];
    let mut rs = vec![0.0f32; tx.len() * half];
    for t in 0..tx.len() {
        let (mut th, mut tw) = (1.0f32, 1.0f32);
        for i in 0..half {
            let (pos, base) = if i < sect { (ty[t], &mut th) } else { (tx[t], &mut tw) };
            let theta = pos as f32 * *base;
            rc[t * half + i] = theta.cos();
            rs[t * half + i] = theta.sin();
            *base *= scale;
        }
    }
    (rc, rs)
}

/// Rotates the Q and K halves of one token's QKV row: d a head, pairs (i, i + d/2) inside each head.
fn rope_row(row: &mut [f32], n: usize, d: usize, cs: &[f32], sn: &[f32]) {
    let half = d / 2;
    for part in 0..2 {
        let base = part * n;
        for hd in 0..n / d {
            let q = base + hd * d;
            for i in 0..half {
                let (a, b) = (row[q + i], row[q + half + i]);
                row[q + i] = a * cs[i] - b * sn[i];
                row[q + half + i] = a * sn[i] + b * cs[i];
            }
        }
    }
}

/// Attention over every patch, no window and no mask: scores, softmax, values. A head is a task and writes only its
/// own columns, so the output does not depend on how the tasks are dealt out.
fn attention(qkv: &[f32], att: &mut [f32], n: usize, d: usize, n_head: usize, ntok: usize) {
    let scale = 1.0 / (d as f32).sqrt();
    // SAFETY: a head writes the columns [o, o + d) of every row and no other task touches them
    let ap = SyncPtr::new(att);
    pool::par_for(n_head, &|hd| {
        let o = hd * d;
        let mut sc = vec![0.0f32; ntok];
        let mut acc = vec![0.0f32; d];
        for t in 0..ntok {
            let tq = &qkv[t * 3 * n + o..t * 3 * n + o + d];
            let mut top = f32::MIN;
            for s in 0..ntok {
                let ks = &qkv[s * 3 * n + n + o..s * 3 * n + n + o + d];
                let mut a = 0.0f32;
                for i in 0..d {
                    a += tq[i] * ks[i];
                }
                sc[s] = a * scale;
                top = top.max(sc[s]);
            }
            let mut sum = 0.0f32;
            for s in 0..ntok {
                sc[s] = (sc[s] - top).exp();
                sum += sc[s];
            }
            let inv = 1.0 / sum;
            acc.fill(0.0);
            for s in 0..ntok {
                let p = sc[s] * inv;
                let vs = &qkv[s * 3 * n + 2 * n + o..s * 3 * n + 2 * n + o + d];
                for i in 0..d {
                    acc[i] += p * vs[i];
                }
            }
            unsafe { ap.slice(t * n + o, d) }.copy_from_slice(&acc);
        }
    });
}

/// ggml's gelu: the tanh approximation, which is what FFN_GELU is and what the reference of this tower runs.
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6_f32 * x * (1.0 + 0.044_715 * x * x)).tanh())
}

/// The exact gelu, for a comparison run (TORC_VIT_GELU=erf).
fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2))
}

/// erf from Abramowitz & Stegun 7.1.26: good to a little under 1e-6, finer than the f32 the tower works in. The
/// coefficients are the published digits, and the accuracy above rests on them, so they stay as written rather than
/// being shortened for a lint.
#[allow(clippy::excessive_precision)]
fn erf(x: f32) -> f32 {
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let p = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    s * (1.0 - (-x * x).exp() * p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::mmproj::{Block, Lin, Vhparams};

    // The pool takes one caller at a time, so every test that reaches a pooled stage (a product, a norm, a bias,
    // a gelu, rope) holds pool::one_caller() first. Without it the harness runs such a test next to the pool's own
    // tests, which re-make that pool under it, and the test binary aborts.

    #[test]
    fn tokens_are_block_order_and_keep_their_patch() {
        // a 4x4 patch grid with merge 2: the first eight tokens are the top-left block, and the merger's fold takes
        // four rows at a time, so block 0 is tokens 0..4 and block 1 (the next column of blocks) is 4..8
        let (tx, ty) = patch_order(4, 4, 2);
        assert_eq!(&tx[..8], &[0, 1, 0, 1, 2, 3, 2, 3]);
        assert_eq!(&ty[..8], &[0, 0, 1, 1, 0, 0, 1, 1]);
        assert_eq!(tx.len(), 16);
    }

    #[test]
    fn rope_pairs_a_row_in_the_first_half_and_a_column_in_the_second() {
        // d = 4: pairs are (0, 2) and (1, 3); the first follows y, the second x, and x restarts at the lowest frequency
        let (rc, _) = rope_tables(&[3, 7], &[5, 11], 4);
        let th0 = 1.0f32; // the lowest pair's theta is the position itself
        assert_eq!(rc[0], (5.0 * th0).cos());
        assert_eq!(rc[1], (3.0 * th0).cos());
        assert_eq!(rc[2], (11.0 * th0).cos());
        assert_eq!(rc[3], (7.0 * th0).cos());
    }

    #[test]
    fn rope_rotates_a_pair_by_its_angle() {
        // one head of 4 in Q and the same in K, turned 90 degrees: (x0, x2) -> (-x2, x0); the second pair, whose
        // cos/sin are (1, 0), stays
        let mut row = vec![1.0f32, 0.0, 2.0, 0.0, 3.0, 4.0, 5.0, 6.0];
        rope_row(&mut row, 4, 4, &[0.0, 1.0], &[1.0, 0.0]);
        assert_eq!(row[0], -2.0);
        assert!((row[2] - 1.0).abs() < 1e-6);
        assert_eq!(row[1], 0.0);
        assert_eq!(row[3], 0.0);
        assert_eq!(row[4], -5.0);
        assert!((row[6] - 3.0).abs() < 1e-6);
        assert_eq!(row[5], 4.0);
    }

    #[test]
    fn layer_norm_of_a_flat_row_is_zero() {
        let _one = pool::one_caller();
        let src = vec![2.0f32; 4];
        let mut dst = vec![7.0f32; 4];
        norm_rows(&src, &mut dst, 4, &[1.0, 1.0, 1.0, 1.0], &[0.0; 4], 1e-6, 1);
        assert!(dst.iter().all(|&v| v.abs() < 1e-6));
    }

    #[test]
    fn gelu_and_erf_hit_their_known_points() {
        assert_eq!(gelu_tanh(0.0), 0.0);
        assert!((gelu_tanh(1.0) - 0.841_2).abs() < 2e-3);
        assert!((gelu_erf(1.0) - 0.841_3).abs() < 2e-3);
        assert!((gelu_erf(-2.0) + 0.045_5).abs() < 2e-3);
        for (x, want) in
            [(0.0f32, 0.0f32), (0.5, 0.520_499_9), (1.0, 0.842_700_8), (-1.0, -0.842_700_8), (3.0, 0.999_977_9)]
        {
            assert!((erf(x) - want).abs() < 2e-6, "erf({x}) = {}, want {want}", erf(x));
        }
    }

    #[test]
    fn a_picture_costs_one_token_per_merged_block() {
        let t = dummy(16, 2, 1152);
        assert_eq!(tokens_for(&t, 768, 768), 24 * 24);
        assert_eq!(tokens_for(&t, 32, 32), 1);
        assert_eq!(tokens_for(&t, 30, 32), 0);
        assert!(!fits(&t, 16, 16)); // a patch, but not a whole merge block
        assert!(fits(&t, 32, 32));
    }

    #[test]
    fn the_position_table_of_its_own_size_is_a_copy() {
        let t = dummy(16, 2, 4);
        let p = t.pos_table(48, 48);
        assert_eq!(p, t.pos);
    }

    #[test]
    fn resizing_the_position_table_keeps_the_corners() {
        let mut t = dummy(16, 2, 1);
        // a table that counts up along x: the corners of a smaller grid have to be the corners of the table
        for y in 0..48usize {
            for x in 0..48usize {
                t.pos[x + 48 * y] = (x + 48 * y) as f32;
            }
        }
        let p = t.pos_table(4, 4);
        assert_eq!(p[0], 0.0); // x = 0, y = 0
        assert_eq!(p[3], 47.0); // x = 47, y = 0
        assert_eq!(p[12], 2256.0); // x = 0, y = 47
        assert_eq!(p[15], 2303.0); // x = 47, y = 47
    }

    #[test]
    fn a_product_is_the_matrix_times_its_rows() {
        // the products go through the pool, and pool tests change the process's pool
        let _one = pool::one_caller();
        // 5 x 64 weights (padded to 256 columns by the loader), 3 rows of input: the reference is the plain f32
        // product of the same numbers. Q8 quantisation moves the result a little, not a lot.
        let cols = 64;
        let mut w = Vec::with_capacity(5 * cols);
        for i in 0..(5 * cols) {
            w.push(((i % 17) as f32 - 8.0) * 0.05);
        }
        let lin = super::super::mmproj::Lin::quant(5, cols, &w);
        let mut src = Vec::with_capacity(3 * cols);
        for i in 0..(3 * cols) {
            src.push(((i % 11) as f32 - 5.0) * 0.25 + 1.0);
        }
        let t = dummy(16, 2, 1152);
        let mut dst = vec![0.0f32; 3 * 5];
        t.product(&lin, &src, cols, 3, &mut dst);
        let mut bad = 0.0f32;
        for (v, r) in dst.chunks_exact(5).enumerate() {
            for (o, &got) in r.iter().enumerate() {
                let want: f32 = (0..cols).map(|k| w[o * cols + k] * src[v * cols + k]).sum();
                bad = bad.max((got - want).abs());
            }
        }
        assert!(bad < 0.05, "the largest difference is {bad}");
    }

    #[test]
    fn a_bias_row_repeats_over_every_row() {
        let _one = pool::one_caller();
        // one bias row, four rows of output: a zip against the bias alone stops after the first row and quietly
        // leaves the rest of the batch unbiassed
        let mut y = vec![0.0f32; 4 * 3];
        activate(&mut y, &[1.0, -2.0, 0.5], 3, |v| v);
        assert_eq!(y, vec![1.0, -2.0, 0.5, 1.0, -2.0, 0.5, 1.0, -2.0, 0.5, 1.0, -2.0, 0.5]);
        let mut z = vec![1.0f32; 2 * 2];
        activate(&mut z, &[1.0, 1.0], 2, gelu_tanh);
        assert!(z.iter().all(|&v| (v - gelu_tanh(2.0)).abs() < 1e-6), "the activation ran on {z:?}");
        let mut q = vec![3.0f32; 2 * 2];
        add_bias(&mut q, &[-1.0, 2.0], 2);
        assert_eq!(q, vec![2.0, 5.0, 2.0, 5.0]);
    }

    #[test]
    fn products_keep_their_shape() {
        let _one = pool::one_caller();
        // the shapes the tower really uses, each against the plain f32 product of the same numbers
        let t = dummy(16, 2, 1152);
        for (rows, cols, ntok) in [
            (5, 64, 3),
            (1152, 768, 16),
            (1152, 768, 1),
            (1152, 256, 16),
            (1152, 256, 1),
            (256, 1152, 16),
            (1152, 4352, 16),
            (3456, 1152, 16),
        ] {
            let mut w = Vec::with_capacity(rows * cols);
            for i in 0..(rows * cols) {
                w.push(((((i * 7 + 13) % 101) as f32) - 50.0) * 0.01);
            }
            let lin = super::super::mmproj::Lin::quant(rows, cols, &w);
            let mut src = Vec::with_capacity(ntok * cols);
            for i in 0..(ntok * cols) {
                src.push(((((i * 11 + 5) % 97) as f32) - 48.0) * 0.02);
            }
            let mut dst = vec![0.0f32; ntok * rows];
            t.product(&lin, &src, cols, ntok, &mut dst);
            // Q8_0 weights and Q8 activations are a lossy standing point: the honest bound is against the sum of
            // the magnitudes going into the product, not against the product, which can cancel to nothing.
            let mut worst = 0.0f64;
            for (v, r) in dst.chunks_exact(rows).enumerate() {
                for (o, &got) in r.iter().take(64).enumerate() {
                    let (mut want, mut l1) = (0.0f64, 0.0f64);
                    for k in 0..cols {
                        let (a, b) = (w[o * cols + k] as f64, src[v * cols + k] as f64);
                        want += a * b;
                        l1 += a.abs() * b.abs();
                    }
                    worst = worst.max((got as f64 - want).abs() / l1.max(1e-9));
                }
            }
            println!("rows {rows} cols {cols} ntok {ntok}: worst share of the magnitude sum {worst:.5}");
            assert!(worst < 0.02, "rows {rows} cols {cols} ntok {ntok} is off by {worst} of the magnitudes");
        }
    }

    /// A tower of the right shape and no weights, for the size and order maths.
    fn dummy(patch: usize, merge: usize, n: usize) -> Tower {
        let hp = Vhparams {
            n_layer: 0,
            n_embd: n,
            n_head: 16,
            n_ff: n,
            patch,
            merge,
            proj: 2048,
            eps: 1e-6,
            mean: [0.5; 3],
            std: [0.5; 3],
            pos_side: 48,
            min_px: 0,
            max_px: 0,
            gelu_erf: false,
        };
        let lin = |rows: usize, cols: usize| Lin {
            rows,
            cols: cols.div_ceil(QK) * QK,
            bytes: vec![0u8; rows * cols.div_ceil(32) * 34],
        };
        let b = || Block {
            qkv: lin(n, n),
            qkv_b: vec![0.0; n],
            out: lin(n, n),
            out_b: vec![0.0; n],
            ln1_w: vec![1.0; n],
            ln1_b: vec![0.0; n],
            ln2_w: vec![1.0; n],
            ln2_b: vec![0.0; n],
            up: lin(n, n),
            up_b: vec![0.0; n],
            down: lin(n, n),
            down_b: vec![0.0; n],
        };
        Tower {
            hp,
            conv: lin(n, 3 * patch * patch),
            conv_b: vec![0.0; n],
            pos: vec![0.0; n * 48 * 48],
            blk: vec![b()],
            post_w: vec![1.0; n],
            post_b: vec![0.0; n],
            mm0: lin(n * 4, n * 4),
            mm0_b: vec![0.0; n * 4],
            mm1: lin(n * 4, 2048),
            mm1_b: vec![0.0; 2048],
        }
    }
}
