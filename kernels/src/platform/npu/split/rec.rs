//! rec.rs - a whole DeltaNet (gated delta net) layer of qwen4exp as one NPU graph (TORC_NPU_LAYER=rec): the q|k|v,
//! z, beta and alpha products, the short convolution with SiLU, the L2 norms of q and k, the recurrence, the gated RMS
//! norm and ssm_out, for a block of n rows. The graph follows llama.cpp's qwen4exp builder (MIT, ggml-org:
//! src/models/qwen4exp.cpp, build_layer_attn_linear and build_norm_gated) op for op, so the HTP runs the kernels it
//! runs for GenieX.
//!
//! The layer's state stays the CPU's: each call copies the convolution window and the recurrent state in and their new
//! values out, so everything that reads or saves the state (decode, marks, checkpoints) is unchanged. The HTP
//! computes the recurrence in half precision, so the values and the state go in multiplied by LIFT (a power of two:
//! exact both ways) and the norm takes the factor out again; small values would otherwise fall below the range where
//! half precision keeps its 11 bits. (The idea of the factor is HexaDragon's, MIT / Apache-2.0.)
//!
//! Not bit-identical to the CPU path; checked against it by tolerance (KL).

use super::super::ggml::{self, Buffer, Ctx, T};

use super::Npu;
use std::ffi::c_void;
use std::time::Instant;

/// The factor the values and the state carry on the NPU (see the module comment).
const LIFT: f32 = 64.0;

/// One DeltaNet layer: its weights' NPU ids and its small tables (host addresses, uploaded once and found by address).
#[derive(Clone, Copy)]
pub struct RecSpec {
    pub qkv: i32,
    pub gate: i32,
    pub beta: i32,
    pub alpha: i32,
    pub out: i32,
    /// the convolution's taps as the file holds them: [channel][tap] (ggml's [taps, channels])
    pub conv_w: *const f32,
    /// per value head: the dt bias and a (-exp(A_log))
    pub dt: *const f32,
    pub a: *const f32,
    /// the gated norm's weights, one head's ds values
    pub norm: *const f32,
    pub taps: usize,
    /// q|k|v channels: 2 nk ds + nv ds
    pub channels: usize,
    pub ds: usize,
    pub nk: usize,
    pub nv: usize,
    pub eps: f32,
    /// q|k|v's product on the CPU, to check the block's last rows against (right); None checks nothing
    pub cpu: Option<CpuMul>,
}

/// A matrix as the CPU has it, and the CPU's product of some rows with it: mul(self, x, y), y = W x for each row of x.
#[derive(Clone, Copy)]
pub struct CpuMul {
    pub ty: u32,
    pub w: *const u8,
    pub bytes: usize,
    pub rows: usize,
    pub cols: usize,
    pub mul: fn(&CpuMul, &[f32], &mut [f32]),
}

/// How far a tile of the NPU's product may be from the CPU's, against the row's middle tile (off_by). Good products
/// stay under 3, a wrong tile is well over it. A false alarm costs one more run of the layer's graph and changes
/// nothing.
pub(super) const OFF: f32 = 3.5;

/// How far the worst tile (32 values) of a row of the NPU's product is from the CPU's, as a multiple of how far the
/// row's middle tile is. The two round their inputs in ways of their own, so every tile is off by a little, and by
/// about as much; a wrong tile is off by several times that. A tile's size is taken as no less than the row's mean, so
/// that tiles of small values say nothing.
pub(super) fn off_by(got: &[f32], want: &[f32]) -> f32 {
    const TILE: usize = super::TILE;
    let size = |v: &mut dyn Iterator<Item = f32>| v.map(|v| v * v).sum::<f32>().sqrt();
    let mean = size(&mut want.iter().copied()) / (want.len() as f32 / TILE as f32).sqrt();
    let mut off: Vec<f32> = got
        .chunks(TILE)
        .zip(want.chunks(TILE))
        .map(|(g, w)| {
            let d = size(&mut g.iter().zip(w).map(|(g, w)| g - w)) / size(&mut w.iter().copied()).max(mean);
            // (a value that is no number is as wrong as can be)
            if d.is_finite() { d } else { f32::MAX }
        })
        .collect();
    off.sort_by(f32::total_cmp);
    match (off.get(off.len() / 2), off.last()) {
        (Some(&mid), Some(&worst)) if worst > 0.0 => worst / mid.max(1e-6),
        _ => 0.0,
    }
}

/// A hyper-connection mixer for a layer graph (qwen4exp's build_hc_mix): its matrices' NPU ids and its norm's
/// weights ([stream][d_model]), uploaded once and found by address.
#[derive(Clone, Copy)]
pub struct MixSpec {
    pub down: i32,
    pub up: i32,
    pub inj: i32,
    pub norm: *const f32,
}

/// The layer graph with its mixes (TORC_NPU_LAYER=hcl): the streams of n rows go in (res, n x hc x dm) and come back
/// after the mixer's part (mix0, the DeltaNet layer, its combine); mix1's output (mixed1, n x dm) and its inject
/// product (inj1, n x hc, before the 1 / hc scale, as hc_mix leaves it) come back for the experts.
#[derive(Clone, Copy)]
pub struct HcSpec {
    pub m0: MixSpec,
    pub m1: MixSpec,
    pub dm: usize,
    pub hc: usize,
    pub res: *mut f32,
    /// another place in Npu::arena for the streams that come out, so that nothing is copied and res keeps what went
    /// in; null for back into res
    pub res_out: *mut f32,
    pub mixed1: *mut f32,
    pub inj1: *mut f32,
    /// the experts' dense parts on mixed1 (TORC_NPU_LAYER=moe): the router's id and logits (n x experts), and the
    /// shared expert's gate, up and down ids and output (n x dm); -1 / null for none
    pub router: i32,
    pub logits: *mut f32,
    pub shared: [i32; 3],
    pub shared_y: *mut f32,
}

/// A narrow product a layer graph gives out (super::WIDE): n rows, `wide` values apart in t, of which the first `cols`
/// go to dst.
pub(super) struct Narrow {
    pub(super) t: T,
    pub(super) dst: *mut f32,
    pub(super) n: usize,
    pub(super) cols: usize,
    pub(super) wide: usize,
}

/// A layer graph in flight (rec_begin): its context and outputs, and where rec_finish writes them.
pub(super) struct RecPend {
    pub(super) c: Ctx,
    /// outputs copied as they are: (tensor, destination, floats)
    pub(super) plain: Vec<(T, *mut f32, usize)>,
    /// outputs whose destination holds what the CPU's path starts from (the streams, and an attention layer's mix):
    /// copied once everything else has been read
    pub(super) over: Vec<(T, *mut f32, usize)>,
    /// the narrow products (the experts' mixer's inject; what a front has of them), written with over
    pub(super) narrow: Vec<Narrow>,
    /// the convolution window and the recurrent state (null for an attention layer's graph, att.rs)
    pub(super) last: T,
    pub(super) new_s: T,
    pub(super) conv: *mut f32,
    pub(super) ssm: *mut f32,
    pub(super) taps: usize,
    pub(super) channels: usize,
    pub(super) wt: Vec<f32>,
    pub(super) sl: Vec<f32>,
    /// what q|k|v's last rows are checked with (right)
    pub(super) check: Option<Check>,
}

impl RecPend {
    /// Of a graph without a DeltaNet layer's state.
    pub(super) fn of(
        c: Ctx,
        plain: Vec<(T, *mut f32, usize)>,
        over: Vec<(T, *mut f32, usize)>,
        narrow: Vec<Narrow>,
    ) -> RecPend {
        let (t, p, wt, sl) = (std::ptr::null_mut(), std::ptr::null_mut(), Vec::new(), Vec::new());
        let (last, new_s, conv, ssm) = (t, t, p, p);
        RecPend { c, plain, over, narrow, last, new_s, conv, ssm, taps: 0, channels: 0, wt, sl, check: None }
    }
}

/// To check a graph's largest product (a DeltaNet layer's q|k|v, a front's q) and run the graph again: the graph, its
/// kind and its inputs (tensor, source, bytes), the product's input and output for the block's last n rows, the output
/// `turned` ([row] fastest) where it is a convolution's window, and the CPU's product.
pub(super) struct Check {
    pub(super) gf: ggml::Graph,
    pub(super) kind: super::Kind,
    pub(super) ins: Vec<(T, *const u8, usize)>,
    pub(super) n: usize,
    pub(super) x: T,
    pub(super) y: T,
    pub(super) turned: bool,
    pub(super) cpu: CpuMul,
}

impl Npu {
    /// A layer graph's inputs set: (tensor, source, bytes). With the copy pool (set_par, TORC_NPU_PARCOPY) and the
    /// tensors' host addresses, in pieces over the pool, as begin does; else one ggml_backend_tensor_set each. Err with
    /// what ggml threw.
    ///
    /// # Safety
    /// Each tensor is this graph's (allocated) and its source holds its bytes.
    pub(super) unsafe fn put_all(&self, jobs: &[(T, *const u8, usize)]) -> Result<(), String> {
        let f = &self.g.f;
        let total: usize = jobs.iter().map(|j| j.2).sum();
        match (self.par.filter(|_| total >= super::PAR_MIN), self.g.get_data) {
            (Some(par), Some(gd)) => {
                let js: Vec<(usize, usize, usize)> =
                    jobs.iter().map(|&(t, s, l)| (t as usize, s as usize, l)).collect();
                // SAFETY: the graph's own tensors at their host addresses (gallocr's, never tiled weights)
                let pieces: Vec<(usize, usize, usize)> = super::pieces_of(&js)
                    .into_iter()
                    .map(|(t, src, off, len)| (unsafe { gd(t as T) } as usize + off, src + off, len))
                    .collect();
                // SAFETY: each piece is a distinct byte range of a tensor of this graph, from the caller's source
                par(pieces.len(), &|i| unsafe {
                    let (dst, src, len) = pieces[i];
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len);
                });
            }
            _ => ggml::call("a layer graph's inputs were copied", || {
                for &(t, src, len) in jobs {
                    // SAFETY: by this function's contract
                    unsafe { (f.ggml_backend_tensor_set)(t, src as *const c_void, 0, len) };
                }
            })?,
        }
        Ok(())
    }

    /// A computed graph's outputs read: (tensor, destination, bytes), as put_all in reverse. After an Err some may have
    /// been written.
    ///
    /// # Safety
    /// Each tensor is this graph's and computed; each destination holds its bytes.
    pub(super) unsafe fn get_all(&self, jobs: &[(T, *mut u8, usize)]) -> Result<(), String> {
        let f = &self.g.f;
        let total: usize = jobs.iter().map(|j| j.2).sum();
        match (self.par.filter(|_| total >= super::PAR_MIN), self.g.get_data) {
            (Some(par), Some(gd)) => {
                let js: Vec<(usize, usize, usize)> =
                    jobs.iter().map(|&(t, d, l)| (t as usize, d as usize, l)).collect();
                // SAFETY: as put_all: (source at the tensor's host address, destination, bytes)
                let pieces: Vec<(usize, usize, usize)> = super::pieces_of(&js)
                    .into_iter()
                    .map(|(t, dst, off, len)| (unsafe { gd(t as T) } as usize + off, dst + off, len))
                    .collect();
                // SAFETY: each piece writes its own byte range of a caller's destination
                par(pieces.len(), &|i| unsafe {
                    let (src, dst, len) = pieces[i];
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len);
                });
            }
            _ => ggml::call("a layer graph's outputs were copied", || {
                for &(t, dst, len) in jobs {
                    // SAFETY: by this function's contract
                    unsafe { (f.ggml_backend_tensor_get)(t, dst as *mut c_void, 0, len) };
                }
            })?,
        }
        Ok(())
    }

    /// The staged expert groups (stage_ffns) added to a layer graph: each its input rows (an input tensor, copied in by
    /// the caller after the allocation: returned in `inputs`), gate and up, SwiGLU, down into its output (pushed onto
    /// `plain`).
    ///
    /// # Safety
    /// c and gf are this graph's; the groups were checked by stage_ffns.
    pub(super) unsafe fn add_ffns(
        &self,
        c: ggml::Ctx,
        gf: ggml::Graph,
        groups: &[super::NpuGroup],
        plain: &mut Vec<(T, *mut f32, usize)>,
        inputs: &mut Vec<(T, *const f32, usize)>,
    ) {
        let f = &self.g.f;
        for x in groups {
            // SAFETY: plain graph construction over uploaded weights
            unsafe {
                let xt = (f.ggml_new_tensor_2d)(c, ggml::F32, x.cols as i64, x.n as i64);
                (f.ggml_set_input)(xt);
                inputs.push((xt, x.x, x.n * x.cols));
                let gate = (f.ggml_mul_mat)(c, self.w[x.ffn[0] as usize].t, xt);
                let up = (f.ggml_mul_mat)(c, self.w[x.ffn[1] as usize].t, xt);
                let h = (f.ggml_swiglu_split)(c, gate, up);
                let d = &self.w[x.ffn[2] as usize];
                let y = (f.ggml_mul_mat)(c, d.t, h);
                (f.ggml_set_output)(y);
                (f.ggml_build_forward_expand)(gf, y);
                plain.push((y, x.ffn_y, x.n * d.rows));
            }
        }
    }

    /// The sizes of staged expert groups, for place.
    pub(super) fn ffn_shape(&self, groups: &[super::NpuGroup]) -> Vec<usize> {
        let rows = |id: i32| self.w[id as usize].rows;
        groups.iter().flat_map(|x| [x.cols, x.n, rows(x.ffn[0]), rows(x.ffn[2])]).collect()
    }

    /// The NPU copy of a small f32 table at p, of shape ne (ggml order), set once and found again by p. None when it
    /// could not be made.
    ///
    /// # Safety
    /// p holds ne's product of floats, unchanged for as long as this Npu lives.
    pub(super) unsafe fn konst(&mut self, p: *const f32, ne: [i64; 4]) -> Option<T> {
        if let Some(&(_, _, t)) = self.konst.get(&(p as usize)) {
            return Some(t);
        }
        let x = self.g.x.as_ref()?;
        let (f, buft) = (&self.g.f, self.g.buft);
        let c = self.g.meta_ctx(1, false);
        if c.is_null() {
            return None;
        }
        // SAFETY: plain ggml calls on a context of one tensor; p holds its floats (this function's contract)
        unsafe {
            let t = (x.ggml_new_tensor_4d)(c, ggml::F32, ne[0], ne[1], ne[2], ne[3]);
            let alloc = || (f.ggml_backend_alloc_ctx_tensors_from_buft)(c, buft);
            let b: Buffer = match ggml::call("a layer's table was given its memory", alloc) {
                Ok(b) if !b.is_null() => b,
                r => {
                    (f.ggml_free)(c);
                    if let Err(e) = r {
                        self.fail(e);
                    }
                    return None;
                }
            };
            let set = || (f.ggml_backend_tensor_set)(t, p as *const c_void, 0, (f.ggml_nbytes)(t));
            let set = ggml::call("a layer's table was copied", set);
            // kept either way, so that drop frees it: after a throw no layer graph looks it up again
            self.konst.insert(p as usize, (c, b, t));
            if let Err(e) = set {
                self.fail(e);
                return None;
            }
            Some(t)
        }
    }

    /// The layer for n rows of x (n x cols, the layer's normed input): y (n x the output's rows) gets ssm_out's
    /// result; conv ([taps - 1][channels], the oldest row first, as the CPU keeps it) and ssm ([nv][ds][ds], each
    /// head's state with the key index fastest) are read and replaced by their values after the block. Returns false,
    /// with nothing written, when the NPU cannot run it (the caller then runs the CPU path).
    ///
    /// # Safety
    /// x holds n * cols floats, y n * rows(out), conv (taps - 1) * channels, ssm nv * ds * ds; the tables in s hold
    /// their sizes (conv_w channels * taps, dt and a nv, norm ds) and live as long as this Npu.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rec_layer(
        &mut self,
        s: &RecSpec,
        x: *const f32,
        cols: usize,
        n: usize,
        y: *mut f32,
        conv: *mut f32,
        ssm: *mut f32,
    ) -> bool {
        // SAFETY: passed on
        unsafe { self.rec_begin(s, x, cols, n, y, conv, ssm, None) && self.rec_finish() }
    }

    /// As rec_layer, but only started: the NPU runs the layer while the caller's thread carries on, and rec_finish
    /// waits for it and writes y, conv and ssm. Until then the NPU takes no other work (apply, begin, mix_open and
    /// rec_begin say no, so their callers use the CPU), and y, conv and ssm must not be touched.
    ///
    /// # Safety
    /// As rec_layer, with y, conv and ssm valid until rec_finish returns; x and the tables are read before this
    /// returns.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rec_begin(
        &mut self,
        s: &RecSpec,
        x: *const f32,
        cols: usize,
        n: usize,
        y: *mut f32,
        conv: *mut f32,
        ssm: *mut f32,
        hcs: Option<&HcSpec>,
    ) -> bool {
        let checked = if hcs.is_some() { self.hcl_ok } else { self.rec_ok };
        // the staged expert groups go with this graph or not at all
        let extra = std::mem::take(&mut self.extra);
        let nodes = 160 + 6 * extra.len();
        // why a layer graph was refused, said once a run for each reason
        static SAID: [std::sync::atomic::AtomicBool; 2] = [const { std::sync::atomic::AtomicBool::new(false) }; 2];
        let say = |i: usize, why: &str| {
            if !SAID[i].swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("npu: DeltaNet layer graph not run: {why}");
            }
        };
        if self.busy || self.broken.is_some() || checked == Some(false) || self.g.x.is_none() || n == 0 {
            say(0, if self.busy { "the NPU was busy" } else { "broken, refused before, or empty" });
            return false;
        }
        if [s.qkv, s.gate, s.out].iter().any(|&id| !self.whole(id)) || !self.ok(s.beta) || !self.ok(s.alpha) {
            return false;
        }
        if let Some(h) = hcs {
            let x = self.g.x.as_ref().unwrap();
            let mixes_ok = |m: &MixSpec| m.inj >= 0 && self.whole(m.down) && self.whole(m.up) && self.ok(m.inj);
            if (h.router >= 0 && !self.whole(h.router))
                || (h.shared[0] >= 0 && h.shared.iter().any(|&i| !self.whole(i)))
            {
                return false;
            }
            if x.hc_pre_gated.is_none() || x.hc_post.is_none() || !mixes_ok(&h.m0) || !mixes_ok(&h.m1) {
                return false;
            }
        }
        // the mixes' norm tables (ggml [d_model, hc])
        let norms = match hcs {
            // SAFETY: the caller's tables, by this function's contract
            Some(h) => unsafe {
                match (
                    self.konst(h.m0.norm, [h.dm as i64, h.hc as i64, 1, 1]),
                    self.konst(h.m1.norm, [h.dm as i64, h.hc as i64, 1, 1]),
                ) {
                    (Some(a), Some(b)) => Some((a, b)),
                    _ => return false,
                }
            },
            None => None,
        };
        let (nn, ds, nk, nv, ch, tl) =
            (n as i64, s.ds as i64, s.nk as i64, s.nv as i64, s.channels as i64, s.taps as i64 - 1);
        let tb = Instant::now();
        // SAFETY: the caller's tables, by this function's contract
        let (cw, dt, a, nw) = unsafe {
            (
                self.konst(s.conv_w, [tl + 1, ch, 1, 1]),
                self.konst(s.dt, [nv, 1, 1, 1]),
                self.konst(s.a, [nv, 1, 1, 1]),
                self.konst(s.norm, [ds, 1, 1, 1]),
            )
        };
        let (Some(cw), Some(dt), Some(a), Some(nw)) = (cw, dt, a, nw) else { return false };
        let (wq, wz, wb, wa, wo) = (
            self.w[s.qkv as usize].t,
            self.w[s.gate as usize].t,
            self.w[s.beta as usize].t,
            self.w[s.alpha as usize].t,
            self.w[s.out as usize].t,
        );
        let out_rows = self.w[s.out as usize].rows;
        let f = &self.g.f;
        let xf = self.g.x.as_ref().unwrap();
        const F: usize = 4;
        // SAFETY: tensors of this context over uploaded weights and tables; every view lies inside its source
        unsafe {
            let c = self.g.meta_ctx(nodes, true);
            if c.is_null() {
                return false;
            }
            let gf = (f.ggml_new_graph_custom)(c, nodes, false);
            let view = |t: T, ne: [i64; 4], nb: [usize; 3], off: usize| {
                (xf.ggml_view_4d)(c, t, ne[0], ne[1], ne[2], ne[3], nb[0], nb[1], nb[2], off)
            };
            // a mixer (qwen4exp build_hc_mix): the streams normed one by one with their weights, the low-rank gate (up
            // of silu of down / hc), the gated mean over the streams, and the inject product
            let hcf = |mx: &MixSpec, normt: T, r: T, h: &HcSpec| {
                let (dmi, hci) = (h.dm as i64, h.hc as i64);
                let inv = 1.0 / h.hc as f32;
                let xn = (f.ggml_mul)(c, (f.ggml_rms_norm)(c, r, s.eps), normt); // [dm, hc, n]
                let flat = (xf.ggml_reshape_4d)(c, xn, dmi * hci, nn, 1, 1);
                // in the graph before the mixer's other products: after them the NPU now and then gives one of its rows
                // wrong (Npu::mix_open)
                let inj = (f.ggml_mul_mat)(c, self.w[mx.inj as usize].t, flat); // [hc, n], before 1 / hc
                (f.ggml_build_forward_expand)(gf, inj);
                let lo =
                    (xf.ggml_silu)(c, (f.ggml_scale)(c, (f.ggml_mul_mat)(c, self.w[mx.down as usize].t, flat), inv));
                let gate = (f.ggml_mul_mat)(c, self.w[mx.up as usize].t, lo); // [hc dm, n]
                let gate = (xf.ggml_reshape_4d)(c, gate, dmi, hci, nn, 1);
                let mixed = (xf.hc_pre_gated.unwrap())(c, xn, gate, inv); // [dm, n]
                (mixed, inj)
            };
            let (mut res_in, mut res_leaf): (T, T) = (std::ptr::null_mut(), std::ptr::null_mut());
            // whether the streams are read where the caller has them (Npu::arena)
            let mut res_there = false;
            let mut inj0: T = std::ptr::null_mut();
            let xt = match (hcs, norms) {
                (Some(h), Some((n0, _))) => {
                    let (dmi, hci) = (h.dm as i64, h.hc as i64);
                    // (in the arena one row a token: ggml gives an input room for a weight's tiles too, 32 rows of them
                    // where a row is one of the 4 streams, which is more than what lies at res)
                    let here = self.in_arena(h.res, n * h.dm * h.hc);
                    res_leaf = if here {
                        (f.ggml_new_tensor_2d)(c, ggml::F32, dmi * hci, nn)
                    } else {
                        (xf.ggml_new_tensor_4d)(c, ggml::F32, dmi, hci, nn, 1)
                    };
                    (f.ggml_set_input)(res_leaf);
                    res_there = self.put_at(res_leaf, h.res, n * h.dm * h.hc);
                    res_in = if here { (xf.ggml_reshape_4d)(c, res_leaf, dmi, hci, nn, 1) } else { res_leaf };
                    let (mixed, inj) = hcf(&h.m0, n0, res_in, h);
                    // [hc, n]: the first of each row's repeats
                    let wide = self.w[h.m0.inj as usize].wide();
                    let row = wide * F;
                    inj0 = if wide == h.hc {
                        inj
                    } else {
                        (f.ggml_cont)(c, view(inj, [h.hc as i64, nn, 1, 1], [row, row * n, row * n], 0))
                    };
                    mixed
                }
                _ => {
                    let xt = (f.ggml_new_tensor_2d)(c, ggml::F32, cols as i64, nn);
                    (f.ggml_set_input)(xt);
                    xt
                }
            };
            let win = (f.ggml_new_tensor_2d)(c, ggml::F32, tl, ch);
            (f.ggml_set_input)(win);
            let st = (xf.ggml_new_tensor_4d)(c, ggml::F32, ds, ds, nv, 1);
            (f.ggml_set_input)(st);

            let qkv = (f.ggml_mul_mat)(c, wq, xt); // [channels, n]
            let z = (f.ggml_mul_mat)(c, wz, xt); // [nv ds, n]
            // a narrow product's own values, the first `cols` of each of its rows (super::WIDE)
            let first = |t: T, cols: usize, wide: usize| {
                if wide == cols {
                    return t;
                }
                let row = wide * F;
                (f.ggml_cont)(c, view(t, [cols as i64, nn, 1, 1], [row, row * n, row * n], 0))
            };
            let beta = first((f.ggml_mul_mat)(c, wb, xt), s.nv, self.w[s.beta as usize].wide()); // [nv, n]
            let beta = (xf.ggml_sigmoid)(c, beta);
            let beta = (xf.ggml_reshape_4d)(c, beta, 1, nv, nn, 1);
            let alpha = first((f.ggml_mul_mat)(c, wa, xt), s.nv, self.w[s.alpha as usize].wide());
            let sp = (xf.ggml_softplus)(c, (f.ggml_add)(c, alpha, dt));
            let g = (xf.ggml_reshape_4d)(c, (f.ggml_mul)(c, sp, a), 1, nv, nn, 1);

            // the window's rows, then the block's: [n + taps - 1, channels]
            let seq = (xf.ggml_concat)(c, win, (xf.ggml_transpose)(c, qkv), 0);
            let col = (n + s.taps - 1) * F;
            let last = (f.ggml_cont)(c, view(seq, [tl, ch, 1, 1], [col, col * s.channels, col * s.channels], n * F));
            (f.ggml_set_output)(last);
            (f.ggml_build_forward_expand)(gf, last);
            let cv = (xf.ggml_silu)(c, (xf.ggml_ssm_conv)(c, seq, cw)); // [channels, n]
            // the product's input for the rows `last` keeps, for the check (only with the mixes: the caller's streams
            // are then as they were until the finish, so the graph can be run again from them)
            let cpu = s.cpu.filter(|m| hcs.is_some() && tl as usize <= n && m.rows == s.channels && m.cols == cols);
            let checked_x = cpu.map(|_| {
                let row = cols * F;
                let v = view(
                    xt,
                    [cols as i64, tl, 1, 1],
                    [row, row * tl as usize, row * tl as usize],
                    (n - tl as usize) * row,
                );
                let v = (f.ggml_cont)(c, v);
                (f.ggml_set_output)(v);
                (f.ggml_build_forward_expand)(gf, v);
                v
            });
            let row = s.channels * F;
            let head = s.ds * F;
            let heads = |count: i64, first: usize| view(cv, [ds, count, nn, 1], [head, row, row * n], first);
            // L2 norm: x / sqrt(sum x^2 + eps), as rms_norm with eps / ds, over sqrt(ds)
            let unit =
                |t: T| (f.ggml_scale)(c, (f.ggml_rms_norm)(c, t, s.eps / s.ds as f32), 1.0 / (s.ds as f32).sqrt());
            let q = unit(heads(nk, 0));
            let k = unit(heads(nk, s.nk * head));
            let v = (f.ggml_scale)(c, heads(nv, 2 * s.nk * head), LIFT);
            let null: T = std::ptr::null_mut();
            let r = (xf.ggml_gated_delta_net_ext)(c, q, k, v, g, beta, st, null, null, null, null, false);
            let att = view(r, [ds, nv, nn, 1], [head, head * s.nv, head * s.nv * n], 0);
            let sn = s.ds * s.ds * s.nv;
            let new_s = (f.ggml_cont)(c, view(r, [sn as i64, 1, 1, 1], [sn * F, sn * F, sn * F], head * s.nv * n));
            (f.ggml_set_output)(new_s);
            (f.ggml_build_forward_expand)(gf, new_s);
            // the gated norm (the factor LIFT comes out here: eps grows by its square), then ssm_out
            let o = (f.ggml_mul)(c, (f.ggml_rms_norm)(c, att, s.eps * LIFT * LIFT), nw);
            let zg = (xf.ggml_sigmoid)(c, (xf.ggml_reshape_4d)(c, z, ds, nv, nn, 1));
            let o = (xf.ggml_reshape_4d)(c, (f.ggml_mul)(c, o, zg), ds * nv, nn, 1, 1);
            let yt = (f.ggml_mul_mat)(c, wo, o); // [out rows, n]
            let mut plain: Vec<(T, *mut f32, usize)> = Vec::new();
            let mut over: Vec<(T, *mut f32, usize)> = Vec::new();
            let mut narrow = Vec::new();
            match (hcs, norms) {
                (Some(h), Some((_, n1))) => {
                    // the combine (qwen4exp build_hc_combine: every stream adds the output times 2 sigmoid(inj / hc)),
                    // then the experts' mixer on the new streams
                    let wts = (f.ggml_scale)(c, (xf.ggml_sigmoid)(c, (f.ggml_scale)(c, inj0, 1.0 / h.hc as f32)), 2.0);
                    let r1 = (xf.hc_post.unwrap())(c, yt, res_in, wts, std::ptr::null_mut()); // [dm, hc, n]
                    let (mixed1, inj1) = hcf(&h.m1, n1, r1, h);
                    let len = n * h.dm * h.hc;
                    if h.res_out.is_null() || !self.put_at(r1, h.res_out, len) {
                        over.push((r1, if h.res_out.is_null() { h.res } else { h.res_out }, len));
                    }
                    let wide = self.w[h.m1.inj as usize].wide();
                    narrow.push(Narrow { t: inj1, dst: h.inj1, n, cols: h.hc, wide });
                    let mut outs = vec![(mixed1, h.mixed1, n * h.dm)];
                    if h.router >= 0 && !h.logits.is_null() {
                        let w = &self.w[h.router as usize];
                        outs.push(((f.ggml_mul_mat)(c, w.t, mixed1), h.logits, n * w.rows));
                    }
                    if h.shared[0] >= 0 && !h.shared_y.is_null() {
                        let [g, u, d] = h.shared.map(|i| self.w[i as usize].t);
                        let act =
                            (f.ggml_swiglu_split)(c, (f.ggml_mul_mat)(c, g, mixed1), (f.ggml_mul_mat)(c, u, mixed1));
                        outs.push(((f.ggml_mul_mat)(c, d, act), h.shared_y, n * h.dm));
                    }
                    for t in [r1, inj1] {
                        (f.ggml_set_output)(t);
                        (f.ggml_build_forward_expand)(gf, t);
                    }
                    for (t, dst, len) in outs {
                        (f.ggml_set_output)(t);
                        (f.ggml_build_forward_expand)(gf, t);
                        if !self.put_at(t, dst, len) {
                            plain.push((t, dst, len));
                        }
                    }
                }
                _ => {
                    (f.ggml_set_output)(yt);
                    (f.ggml_build_forward_expand)(gf, yt);
                    plain.push((yt, y, n * out_rows));
                }
            }

            let mut ffn_in: Vec<(T, *const f32, usize)> = Vec::new();
            self.add_ffns(c, gf, &extra, &mut plain, &mut ffn_in);
            if checked.is_none() {
                // asked once, node by node: a backend that refuses one op leaves the layer to the CPU for good
                let mut refused = None;
                for i in 0..(f.ggml_graph_n_nodes)(gf) {
                    let t = (xf.ggml_graph_node)(gf, i);
                    if !(f.ggml_backend_supports_op)(self.g.be, t) {
                        refused = Some(std::ffi::CStr::from_ptr((xf.ggml_op_desc)(t)).to_string_lossy().into_owned());
                        break;
                    }
                }
                if hcs.is_some() {
                    self.hcl_ok = Some(refused.is_none());
                } else {
                    self.rec_ok = Some(refused.is_none());
                }
                if let Some(op) = refused {
                    eprintln!("npu: the backend does not take {op} of the DeltaNet layer graph; the CPU runs it");
                    (f.ggml_free)(c);
                    return false;
                }
            }
            // (5 and 6: a layer without and with its mixes, which no other kind's shape starts with)
            let rows = |id: i32| if id >= 0 { self.w[id as usize].rows } else { 0 };
            let mut shape = vec![5 + hcs.is_some() as usize, n, cols, s.taps, s.channels, s.ds, s.nk, s.nv, out_rows];
            if let Some(h) = hcs {
                shape.extend([h.dm, h.hc, rows(h.m0.down), rows(h.m1.down)]);
                shape.extend([if h.logits.is_null() { 0 } else { rows(h.router) }]);
                shape.extend([if h.shared_y.is_null() { 0 } else { rows(h.shared[0]) }]);
            }
            // what has a place in the arena is not in the plan
            shape.extend([res_there as usize, over.len(), plain.len(), ffn_in.len(), checked_x.is_some() as usize]);
            shape.extend(self.ffn_shape(&extra));
            match Self::place(&self.g, self.galloc, &mut self.planned, shape, gf) {
                Ok(true) => {}
                r => {
                    (f.ggml_free)(c);
                    say(1, "the graph's memory");
                    if let Err(e) = r {
                        self.fail(e);
                    }
                    return false;
                }
            }
            self.build_s += tb.elapsed().as_secs_f64();
            let tc = Instant::now();
            // the inputs: x as it is; the window transposed to [channels][taps - 1]; the state times LIFT
            let mut ins: Vec<(T, *const u8, usize)> = match hcs {
                Some(_) if res_there => Vec::new(),
                Some(h) => vec![(res_leaf, h.res as *const u8, n * h.dm * h.hc * F)],
                None => vec![(xt, x as *const u8, n * cols * F)],
            };
            let mut wt = vec![0f32; s.channels * (s.taps - 1)];
            for r in 0..s.taps - 1 {
                for chn in 0..s.channels {
                    wt[chn * (s.taps - 1) + r] = *conv.add(r * s.channels + chn);
                }
            }
            ins.push((win, wt.as_ptr() as *const u8, wt.len() * F));
            for &(t, src, len) in &ffn_in {
                ins.push((t, src as *const u8, len * F));
            }
            let sl: Vec<f32> = std::slice::from_raw_parts(ssm, sn).iter().map(|v| v * LIFT).collect();
            ins.push((st, sl.as_ptr() as *const u8, sn * F));
            let free = f.ggml_free;
            if let Err(e) = self.put_all(&ins) {
                free(c);
                self.fail(e);
                return false;
            }
            self.copy_in_s += tc.elapsed().as_secs_f64();
            if !self.queue(gf, super::Kind::Rec) {
                // as begin: its memory may go once whatever was queued of it is done, waited for with the limit
                if self.drain() {
                    free(c);
                }
                return false;
            }
            self.graphs += 1;
            self.busy = true;
            self.rec_pend = Some(RecPend {
                c,
                plain,
                over,
                narrow,
                last,
                new_s,
                conv,
                ssm,
                taps: s.taps,
                channels: s.channels,
                wt,
                sl,
                // (wt's and sl's values stay where they are when the vectors move)
                check: checked_x.zip(cpu).map(|(x, cpu)| Check {
                    gf,
                    kind: super::Kind::Rec,
                    ins,
                    n: s.taps - 1,
                    x,
                    y: last,
                    turned: true,
                    cpu,
                }),
            });
        }
        // the helper flushes the graph to the DSP and waits; rec_finish waits for the helper, at most TORC_NPU_WAIT_S
        if self.waiter.start() {
            return true;
        }
        // no helper (it ended): what is queued cannot be waited for with a limit, so the NPU is given up with the graph
        // and its buffers left as they are (give_up: the DSP may still write to them), and the CPU runs the layer
        self.rec_pend = None;
        self.give_up("the thread that waits for it has ended".into());
        false
    }

    /// Waits for the layer graph rec_begin started and writes y, conv and ssm. False when none is in flight or it did
    /// not run (then nothing was written, and the caller must run the layer on the CPU from the state it still has).
    pub fn rec_finish(&mut self) -> bool {
        let Some(mut p) = self.rec_pend.take() else { return false };
        // with the limit of every wait on the NPU (Npu::wait): a graph that threw is failed, one that gave no answer
        // is given up, and then nothing of it may be freed or read (the DSP may still be writing to it)
        let ok = self.wait() && self.right(&mut p);
        self.busy = false;
        if self.lost {
            return false;
        }
        let to = Instant::now();
        // SAFETY: the graph is computed; the destinations are the caller's, valid until now (rec_begin's contract)
        let got = if ok { unsafe { self.rec_outputs(&mut p) } } else { Ok(()) };
        // SAFETY: the graph's context, no longer in flight
        unsafe { (self.g.f.ggml_free)(p.c) };
        if let Err(e) = got {
            self.fail(e);
            return false;
        }
        if ok {
            self.copy_out_s += to.elapsed().as_secs_f64();
        }
        ok
    }

    /// Checks a computed graph's largest product (Check) by its last rows, and runs the graph again when they are
    /// wrong. False when that failed (as wait).
    ///
    /// GenieX 0.13 can give 32 neighbouring outputs of the product wrong, by a few percent, in every row of a block.
    /// Run again, the same graph is right. The rows kept for the next block's convolution show it, so the CPU makes
    /// those and compares. A run that gives the same bits as the one before it is taken as it is, whatever the check
    /// says: the fault does not repeat itself.
    fn right(&mut self, p: &mut RecPend) -> bool {
        const F: usize = 4;
        let Some(ck) = p.check.take() else { return true };
        let (tl, rows) = (ck.n, ck.cpu.rows);
        let mut x = vec![0f32; tl * ck.cpu.cols];
        let mut want = vec![0f32; tl * rows];
        let mut before: Vec<u32> = Vec::new();
        for _ in 0..3 {
            let mut w = vec![0f32; tl * rows];
            let outs = [(ck.y, w.as_mut_ptr() as *mut u8, w.len() * F), (ck.x, x.as_mut_ptr() as *mut u8, x.len() * F)];
            // SAFETY: the graph is computed, and each destination holds its tensor's bytes
            if let Err(e) = unsafe { self.get_all(&outs) } {
                self.fail(e);
                return false;
            }
            (ck.cpu.mul)(&ck.cpu, &x, &mut want);
            let off = (0..tl)
                .map(|r| {
                    let at = |ch: usize| if ck.turned { ch * tl + r } else { r * rows + ch };
                    let got: Vec<f32> = (0..rows).map(|ch| w[at(ch)]).collect();
                    off_by(&got, &want[r * rows..(r + 1) * rows])
                })
                .fold(0.0, f32::max);
            let bits: Vec<u32> = w.iter().map(|v| v.to_bits()).collect();
            if off < OFF || bits == before {
                return true;
            }
            before = bits;
            self.again += 1;
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("npu: a layer's result looked wrong, so the layer was run again (said once)");
            }
            // SAFETY: the graph's inputs, whose sources are as they were: nothing of its outputs has been written
            if let Err(e) = unsafe { self.put_all(&ck.ins) } {
                self.fail(e);
                return false;
            }
            if !self.queue(ck.gf, ck.kind) {
                self.drain();
                return false;
            }
            if !self.waiter.start() {
                self.give_up("the thread that waits for it has ended".into());
                return false;
            }
            if !self.wait() {
                return false;
            }
        }
        true
    }

    /// A computed layer graph's outputs to where they go. Err with what ggml threw: what the CPU's path starts from
    /// (RecPend's over, the window and the state) is then as it was before the layer, since it is written last, from
    /// what has been read by then.
    ///
    /// # Safety
    /// p's graph is computed, and its destinations are valid.
    unsafe fn rec_outputs(&mut self, p: &mut RecPend) -> Result<(), String> {
        const F: usize = 4;
        let mut outs: Vec<(T, *mut u8, usize)> = p.plain.iter().map(|&(t, d, l)| (t, d as *mut u8, l * F)).collect();
        if !p.last.is_null() {
            outs.push((p.last, p.wt.as_mut_ptr() as *mut u8, p.wt.len() * F));
            outs.push((p.new_s, p.sl.as_mut_ptr() as *mut u8, p.sl.len() * F));
        }
        // p.over comes straight from the tensors' host addresses: that is the copy ggml_backend_tensor_get makes of a
        // graph's own tensor, and it cannot throw. Where the library gives no addresses it goes through the stage
        let at = self.g.get_data;
        let mut rows: Vec<Vec<f32>> = p.narrow.iter().map(|i| vec![0f32; i.n * i.wide]).collect();
        for (i, rows) in p.narrow.iter().zip(&mut rows) {
            outs.push((i.t, rows.as_mut_ptr() as *mut u8, rows.len() * F));
        }
        let need: usize = p.over.iter().map(|o| o.2).sum();
        if at.is_none() && self.stage.len() < need {
            self.stage.resize(need, 0.0);
        }
        let mut from: Vec<*const f32> = Vec::with_capacity(p.over.len());
        let mut off = 0;
        for &(t, _, len) in &p.over {
            from.push(match at {
                // SAFETY: an output tensor of the graph, allocated
                Some(at) => unsafe { at(t) as *const f32 },
                None => {
                    let s = self.stage[off..off + len].as_mut_ptr();
                    outs.push((t, s as *mut u8, len * F));
                    off += len;
                    s
                }
            });
        }
        // SAFETY: the graph's tensors, computed, and destinations of their sizes (this function's contract)
        unsafe {
            self.get_all(&outs)?;
            for (&(_, dst, len), src) in p.over.iter().zip(from) {
                std::ptr::copy_nonoverlapping(src, dst, len);
            }
            for (i, rows) in p.narrow.iter().zip(&rows) {
                for (r, row) in rows.chunks_exact(i.wide).enumerate() {
                    std::ptr::copy_nonoverlapping(super::agreed(row, i.cols).as_ptr(), i.dst.add(r * i.cols), i.cols);
                }
            }
            if !p.last.is_null() {
                let tl = p.taps - 1;
                for r in 0..tl {
                    for chn in 0..p.channels {
                        *p.conv.add(r * p.channels + chn) = p.wt[chn * tl + r];
                    }
                }
                for (d, v) in std::slice::from_raw_parts_mut(p.ssm, p.sl.len()).iter_mut().zip(&p.sl) {
                    *d = v / LIFT;
                }
            }
        }
        Ok(())
    }
}
