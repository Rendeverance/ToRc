//! rec.rs - the gated DeltaNet layer.
//!
//! For qwen35moe (where value head h reads key head h % n_key_heads, and the state is fp16): the q|k|v and z products,
//! the beta and alpha dots, the causal convolution with SiLU, the L2 norms of the q and k heads, the recurrence
//! (kernels::delta_rule_h, four state rows at a time), the gated RMS norm, and ssm_out. qwen3next and qwen4exp use the
//! same layer with their own products and an f32 state. A layer takes three sweeps of the pool, for a token or a block:
//! the products together with the beta and alpha dots; then the convolution (one item per key head) and the recurrence
//! (one item per 32 state rows of a value head), as stages of one sweep where waiting is safe; then ssm_out, which for
//! a token is that sweep's third stage.

use crate::act::silu;
use crate::hparams::Hparams;
use crate::moe::Mat;
use crate::pool::{Stage, SyncPtr};
use crate::weights::Weights;
use format::{Result, err};
use kernels::{Q8m, Q8s, QK, ops as kops};

/// The fewest state rows a recurrence item takes (the step kernels work on rows in fours, the state on 16-wide lanes).
const MIN_ROWS: usize = 16;

/// TORC_REC_F32=1: the DeltaNet state in f32 (as qwen4exp keeps it) instead of fp16, which rounds every state number
/// back to an 11-bit mantissa after each token. A test of how much that rounding moves the model; the bits change.
pub static REC_F32: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| crate::switches::on("TORC_REC_F32"));

// TORC_GDN_CHUNK=n: tokens per chunk for the KDA recurrence's chunked form, off by default (0) so a run reads the same
// bits as the sequential kernel. The chunked form reassociates the fp32 accumulation and rounds the fp16 state once per
// chunk instead of once per token, so its output depends on where each chunk starts: a different prompt block, or a
// follow-up turn that begins mid-chunk, moves the bits. 32 is the chunk measured to be worth it; anything past the
// kernel's limit (64) is taken as 64. It replaces the prefill block path's token chain (decode and short verify blocks
// keep using the sequential step).

/// The rows of a value head's state per recurrence item in rec_core, for `nv` heads of `ds` rows. On ARM64, the whole
/// head. On x86 the head is halved until there are four items per pool thread or a half would drop below MIN_ROWS:
/// heads whose alphas are near zero make every product a denormal (each a microcode assist on x86), and smaller items
/// spread those heads over the threads. TORC_REC_ROWS=r (a multiple of MIN_ROWS that divides the head) overrides it.
/// The rows are independent, so the bits are the same.
fn rec_rows(ds: usize, nv: usize) -> usize {
    static R: std::sync::LazyLock<Option<usize>> = std::sync::LazyLock::new(|| crate::switches::num("TORC_REC_ROWS"));
    match *R {
        Some(r) if r >= MIN_ROWS && r % MIN_ROWS == 0 && ds.is_multiple_of(r) => r,
        _ if cfg!(target_arch = "aarch64") => ds,
        _ => {
            let want = 4 * crate::pool::get().threads.max(1);
            let mut r = ds;
            while r.is_multiple_of(2) && r / 2 >= MIN_ROWS && nv * (ds / r) < want {
                r /= 2;
            }
            r
        }
    }
}

/// One recurrence step over rows of a head's state (v.len() rows of ds): kernels::delta_rule_h four rows at a time, or
/// else (with TORC_GDN=0, or for a shape it does not take) the portable step, with the same bits.
#[allow(clippy::too_many_arguments)]
fn gdn_head(
    state: &mut [u16],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta: f32,
    q_scale: f32,
    o: &mut [f32],
    ds: usize,
) {
    static NATIVE: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| crate::switches::get("TORC_GDN").is_none_or(|v| v != "0"));
    if *NATIVE && kernels::delta_rule_h(state, q, k, v, alpha, beta, q_scale, o, ds) {
        return;
    }
    kernels::delta_rule_h_scalar(state, q, k, v, alpha, beta, q_scale, o, ds)
}

pub struct RecLayer {
    pub l: u32,
    pub conv_taps: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub a: Vec<f32>,
    pub beta_w: Vec<f32>,
    pub alpha_w: Vec<f32>,
    pub norm_w: Vec<f32>,
    /// qwen4exp (hc.rs): the betas and alphas are summed in f64 over the bf16 mix, softplus is ggml's, the output is
    /// gated by sigmoid(z) after a plain RMS norm, and ssm_out's input is quantised as ggml does it
    pub hc: bool,
    /// lfm2moe: a short convolution layer instead of DeltaNet (short_block): in_proj makes b, c and x; the convolution
    /// runs over b x on each channel (conv_taps, [tap][channel]), then is gated by c and goes through out_proj
    pub short: bool,
    /// bailingmoe3 (Ling): KDA. q, k and v are separate matrices with separate convolutions, the decay is per channel
    /// (alpha holds d_inner entries per token, kda_products) instead of one per head, and the output norm is gated by
    /// sigmoid(g_a x) the way hc gates it
    pub kda: bool,
}

/// The recurrent state of one layer: the convolution's last d_conv - 1 inputs, the fp16 DeltaNet state (for qwen4exp it
/// is f32, held as pairs of u16 in the same buffer, twice as long and 4-aligned: see rec_core), and the log that makes
/// a block revertible (for MTP verification). During a revertible block, `conv` and `ssm` stay as the state before it
/// (the base), and the block's state is the log's tip. Clone: a server's slots (TORC_SLOTS) start from copies.
#[derive(Clone)]
pub struct RecState {
    pub conv: Vec<f32>,
    pub ssm: Vec<u16>,
    log: RecLog,
}

/// A revertible block: the block's state (the tip - the state before it stays in RecState as the base), and each of its
/// tokens' inputs to the state (the pre-convolution q|k|v row, beta and alpha). The block's first call reads the base
/// and writes the tip (each head's rows are copied over before their first step), and later calls work on the tip in
/// place. If everything is kept, the tip becomes the state (a swap). Rolling back to the first `kept` tokens means
/// taking the base, untouched, and running those tokens' convolution and recurrence again from the log, with the same
/// kernels in the same order, which gives the same bits as a block of `kept` tokens. The buffers are kept between uses.
#[derive(Default, Clone)]
struct RecLog {
    active: bool,
    /// whether the tip holds the block's state (a call has run since begin)
    live: bool,
    n: usize,
    conv: Vec<f32>,
    ssm: Vec<u16>,
    mixed: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
}

/// A tensor's rows as f32: F32 as it is, f16/bf16 widened, and a quantised type dequantised whole.
fn f32_rows(w: &Weights, l: u32, suffix: &str, d0: usize, d1: usize) -> Result<Vec<f32>> {
    let t = w.layer(l, suffix)?;
    if t.t.dims[0] as usize != d0 || t.t.dims[1] as usize != d1 {
        return err(format!("blk.{l}.{suffix}: unexpected shape"));
    }
    match t.t.ty {
        0 => t.f32s(),
        1 => Ok(t.data.chunks_exact(2).map(|b| kernels::f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect()),
        30 => Ok(t
            .data
            .chunks_exact(2)
            .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
            .collect()),
        ty => {
            let mut y = vec![0.0; d0 * d1];
            if kops::block_size(ty).is_none() || !d0.is_multiple_of(QK) {
                return err(format!("blk.{l}.{suffix}: type {ty} not readable"));
            }
            kops::dequantize(ty, t.data, &mut y);
            Ok(y)
        }
    }
}

impl RecLayer {
    pub fn load(w: &Weights, h: &Hparams, l: u32) -> Result<RecLayer> {
        if h.short_conv > 0 {
            return Self::load_short(w, h, l);
        }
        let s = h.ssm.as_ref().ok_or_else(|| format::Error("no SSM hyperparameters".into()))?;
        let (dm, nv) = (h.d_model as usize, s.n_value_heads as usize);
        let cc = conv_width(h);
        let dc = s.d_conv as usize;
        if h.kda {
            // KDA: one convolution each for q, k and v (each [channel][tap] with d_inner channels), laid out in the
            // same q|k|v channel order as the others' single convolution
            let d_inner = s.d_inner as usize;
            let mut conv_taps = vec![0.0; dc * cc];
            for (part, name) in ["ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight"].iter().enumerate()
            {
                let conv = w.layer(l, name)?.f32s()?;
                if conv.len() != dc * d_inner {
                    return err(format!("blk.{l}.{name}: unexpected size"));
                }
                for ch in 0..d_inner {
                    for i in 0..dc {
                        conv_taps[i * cc + part * d_inner + ch] = conv[ch * dc + i];
                    }
                }
            }
            return Ok(RecLayer {
                l,
                conv_taps,
                // KDA's dt bias is per channel and its a per head; the decay matrix is ssm_f_a (used at the products,
                // kda_products), and there is no ssm_alpha
                dt_bias: w.layer(l, "ssm_dt.bias")?.f32s()?,
                a: w.layer(l, "ssm_a")?.f32s()?,
                beta_w: f32_rows(w, l, "ssm_beta.weight", dm, nv)?,
                alpha_w: Vec::new(),
                norm_w: w.layer(l, "ssm_norm.weight")?.f32s()?,
                hc: false,
                short: false,
                kda: true,
            });
        }
        let conv = w.layer(l, "ssm_conv1d.weight")?.f32s()?;
        if conv.len() != dc * cc {
            return err(format!("blk.{l}.ssm_conv1d.weight: unexpected size"));
        }
        let mut conv_taps = vec![0.0; dc * cc];
        for ch in 0..cc {
            for i in 0..dc {
                conv_taps[i * cc + ch] = conv[ch * dc + i];
            }
        }
        Ok(RecLayer {
            l,
            conv_taps,
            dt_bias: w.layer(l, "ssm_dt.bias")?.f32s()?,
            a: w.layer(l, "ssm_a")?.f32s()?,
            beta_w: if h.next { Vec::new() } else { f32_rows(w, l, "ssm_beta.weight", dm, nv)? },
            alpha_w: if h.next { Vec::new() } else { f32_rows(w, l, "ssm_alpha.weight", dm, nv)? },
            norm_w: w.layer(l, "ssm_norm.weight")?.f32s()?,
            hc: h.hc > 0,
            short: false,
            kda: false,
        })
    }

    /// An lfm2moe short-convolution layer: its taps (shortconv.conv.weight, [channel][tap] in the file) laid out as
    /// [tap][channel].
    fn load_short(w: &Weights, h: &Hparams, l: u32) -> Result<RecLayer> {
        let (dm, nt) = (h.d_model as usize, h.short_conv as usize);
        let conv = w.layer(l, "shortconv.conv.weight")?.f32s()?;
        if conv.len() != nt * dm {
            return err(format!("blk.{l}.shortconv.conv.weight: unexpected size"));
        }
        let mut conv_taps = vec![0.0; nt * dm];
        for ch in 0..dm {
            for i in 0..nt {
                conv_taps[i * dm + ch] = conv[ch * nt + i];
            }
        }
        Ok(RecLayer {
            l,
            conv_taps,
            dt_bias: Vec::new(),
            a: Vec::new(),
            beta_w: Vec::new(),
            alpha_w: Vec::new(),
            norm_w: Vec::new(),
            hc: false,
            short: true,
            kda: false,
        })
    }
}

/// alpha entries per token: one per value channel (KDA), or one per value head (the others)
fn n_alpha(h: &Hparams, ly: &RecLayer) -> usize {
    let s = h.ssm.as_ref().unwrap();
    if ly.kda { s.d_inner as usize } else { s.n_value_heads as usize }
}

/// the layer's output projection: KDA layers name it attn_output, the others ssm_out
fn out_w(ly: &RecLayer) -> &'static str {
    if ly.kda { "attn_output.weight" } else { "ssm_out.weight" }
}

/// lfm2moe's short convolution for n tokens in order (n = 1 for a decoded token): in_proj for all n at once, giving
/// b, c and x per token; then on each channel, token by token, the convolution over the last l_cache values of b x
/// (the state holds the l_cache - 1 before them, oldest first), gated by c; then out_proj for all n, added to x. As
/// llama.cpp's build_shortconv_block (ggml_ssm_conv). No revertible blocks: the model has no MTP block.
pub fn short_block(
    w: &Weights,
    h: &Hparams,
    ly: &RecLayer,
    st: &mut RecState,
    xq: Q8s,
    x: &mut [f32],
    n: usize,
) -> Result<()> {
    let (dm, nt) = (h.d_model as usize, h.short_conv as usize);
    let keep = nt - 1;
    let mut bcx = crate::scratch::buf::<f32>("short.bcx", n * 3 * dm);
    let tin = w.layer(ly.l, "shortconv.in_proj.weight")?;
    crate::moe::apply_group_multi(&mut [(Mat::of(&tin), &mut bcx[..])], xq, n);
    let mut y = crate::scratch::buf::<f32>("short.y", n * dm);
    let (yp, cp) = (SyncPtr::new(&mut y[..]), SyncPtr::new(&mut st.conv[..]));
    // channels in chunks of 64: a channel's state and steps are its own, so the order across chunks does not matter
    crate::pool::par_for(dm.div_ceil(64), &|c| {
        for ch in c * 64..(c * 64 + 64).min(dm) {
            // SAFETY: chunk c owns its channels' state rows and outputs
            unsafe {
                let mut win = [0f32; 8];
                for k in 0..keep {
                    win[k] = *cp.at(k * dm + ch);
                }
                for t in 0..n {
                    let row = &bcx[t * 3 * dm..(t + 1) * 3 * dm];
                    win[keep] = row[ch] * row[2 * dm + ch];
                    let mut acc = 0f32;
                    for k in 0..nt {
                        acc += ly.conv_taps[k * dm + ch] * win[k];
                    }
                    *yp.at(t * dm + ch) = row[dm + ch] * acc;
                    win.copy_within(1..nt, 0);
                }
                for k in 0..keep {
                    *cp.at(k * dm + ch) = win[k];
                }
            }
        }
    });
    let nb = dm / QK;
    let mut yq = crate::scratch::q8("short.yq", n * nb);
    for t in 0..n {
        kops::q8k_quantize(&y[t * dm..(t + 1) * dm], yq.sub_mut(t * nb..(t + 1) * nb));
    }
    let mut out = crate::scratch::buf::<f32>("short.out", n * dm);
    let tout = w.layer(ly.l, "shortconv.out_proj.weight")?;
    crate::moe::apply_group_multi(&mut [(Mat::of(&tout), &mut out[..])], yq.view(), n);
    for (xr, o) in x.chunks_exact_mut(dm).zip(out.chunks_exact(dm)) {
        for i in 0..dm {
            xr[i] += o[i];
        }
    }
    Ok(())
}

/// The q, k and v channels: 2 x the key dimension + d_inner.
pub fn conv_width(h: &Hparams) -> usize {
    let s = h.ssm.as_ref().unwrap();
    2 * (s.n_key_heads * s.ds) as usize + s.d_inner as usize
}

impl RecState {
    /// The bytes this state's buffers hold, its rollback log's too: what the state costs a slot in memory
    /// (Model::seq_mem).
    pub fn bytes(&self) -> usize {
        let l = &self.log;
        4 * (self.conv.len() + l.conv.len() + l.mixed.len() + l.beta.len() + l.alpha.len())
            + 2 * (self.ssm.len() + l.ssm.len())
    }

    /// The tokens of the revertible block in progress, if one is: the most `commit` may keep.
    pub fn logged(&self) -> Option<usize> {
        self.log.active.then_some(self.log.n)
    }

    pub fn new(h: &Hparams) -> RecState {
        // lfm2moe's short convolution: the last l_cache - 1 values of b x per channel, and no recurrent state
        if h.short_conv > 0 {
            return RecState {
                conv: vec![0.0; (h.short_conv as usize - 1) * h.d_model as usize],
                ssm: Vec::new(),
                log: RecLog::default(),
            };
        }
        let s = h.ssm.as_ref().unwrap();
        RecState {
            conv: vec![0.0; (s.d_conv as usize - 1) * conv_width(h)],
            ssm: vec![0; (s.n_value_heads * s.ds * s.ds) as usize * if h.hc > 0 || *REC_F32 { 2 } else { 1 }],
            log: RecLog::default(),
        }
    }

    /// Goes back to the start of a sequence (a pipeline worker's next run): a zero state.
    pub fn clear(&mut self) {
        self.conv.fill(0.0);
        self.ssm.fill(0);
        // and no revertible block left open by a run that ended in the middle of a verify
        self.log.active = false;
        self.log.live = false;
    }

    /// Starts a revertible block: the state as it is now stays as the base, and the block writes the tip and logs its
    /// inputs (rec_block only). There is no copy, since the tip's contents are rewritten before they are read.
    pub fn begin(&mut self) {
        let lg = &mut self.log;
        lg.conv.resize(self.conv.len(), 0.0);
        lg.ssm.resize(self.ssm.len(), 0);
        lg.mixed.clear();
        lg.beta.clear();
        lg.alpha.clear();
        lg.n = 0;
        lg.live = false;
        lg.active = true;
    }
}

/// The longest revertible block (an MTP pass is at most 9 tokens).
pub const LOG_MAX: usize = 64;

/// Ends a revertible block, keeping its first `kept` tokens. If all are kept, the tip becomes the state (a swap of
/// buffers); if fewer, the tip is dropped and the kept tokens' convolution and recurrence run again from the log on the
/// base, in place (with their outputs thrown away).
pub fn commit(h: &Hparams, ly: &RecLayer, st: &mut RecState, kept: usize) {
    if !st.log.active || ly.short {
        return;
    }
    st.log.active = false;
    let live = std::mem::replace(&mut st.log.live, false);
    let n = st.log.n;
    assert!(kept <= n, "commit {kept} of a block of {n}");
    let RecState { conv, ssm, log } = st;
    if kept == n {
        if live {
            std::mem::swap(conv, &mut log.conv);
            std::mem::swap(ssm, &mut log.ssm);
        }
        return;
    }
    if kept > 0 {
        let s = h.ssm.as_ref().unwrap();
        let (cc, nv, d_inner) = (conv_width(h), s.n_value_heads as usize, s.d_inner as usize);
        let z = vec![0.0f32; kept * d_inner];
        let mut att = vec![0.0f32; kept * d_inner];
        let mut prof = crate::Laps::start(&REC_NS);
        rec_core(
            h,
            ly,
            None,
            conv,
            None,
            ssm,
            &log.mixed[..kept * cc],
            &z,
            &log.beta[..kept * nv],
            &log.alpha[..kept * n_alpha(h, ly)],
            &mut att,
            kept,
            None,
            &mut prof,
        );
    }
}

/// ((0+4) + (2+6)) + ((1+5) + (3+7)) over two 4-lane accumulators.
fn hsum4x2(a: [f32; 4], b: [f32; 4]) -> f32 {
    let s: [f32; 4] = std::array::from_fn(|l| a[l] + b[l]);
    (s[0] + s[2]) + (s[1] + s[3])
}

/// A sum of squares in the NEON norm kernels' order: lanes i..i+4 in a0 and i+4..i+8 in a1, fused, 8 at a time.
fn sumsq8(x: &[f32]) -> f32 {
    let (mut a0, mut a1) = ([0.0f32; 4], [0.0f32; 4]);
    for i in (0..x.len()).step_by(8) {
        for l in 0..4 {
            a0[l] = x[i + l].mul_add(x[i + l], a0[l]);
            a1[l] = x[i + 4 + l].mul_add(x[i + 4 + l], a1[l]);
        }
    }
    hsum4x2(a0, a1)
}

/// qwen3next's products for n tokens (ssm_in). ssm_in has rows 2 n_key_heads ds + 2 d_inner, grouped per key head g as
/// [q_g, k_g, v of its rf value heads, z of them], and ssm_ba has rows 2 n_value_heads, per g: rf betas, then rf
/// alphas. Both are quantised products of xq (one vector as in rec_token, more as in rec_block, with the same bits).
/// Then each token's row is unpacked into the convolution's order (q block, k block, v block) and z by value head,
/// along with the betas and decays.
#[allow(clippy::too_many_arguments)]
fn next_products(
    w: &Weights,
    h: &Hparams,
    ly: &RecLayer,
    xq: Q8s,
    n: usize,
    mixed: &mut [f32],
    z: &mut [f32],
    beta: &mut [f32],
    alpha: &mut [f32],
) -> Result<()> {
    let s = h.ssm.as_ref().unwrap();
    let (ds, nkh, nv, d_inner) = (s.ds as usize, s.n_key_heads as usize, s.n_value_heads as usize, s.d_inner as usize);
    let (rf, kd, cc) = (nv / nkh, nkh * ds, conv_width(h));
    let (gsz, qkvz) = (2 * ds + 2 * ds * rf, 2 * nkh * ds + 2 * d_inner);
    let mut big = crate::scratch::buf::<f32>("rec.big", n * qkvz);
    let mut ba = crate::scratch::buf::<f32>("rec.ba", n * 2 * nv);
    let (ti, tb) = (w.layer(ly.l, "ssm_in.weight")?, w.layer(ly.l, "ssm_ba.weight")?);
    let mut jobs = [(Mat::of(&ti), &mut big[..]), (Mat::of(&tb), &mut ba[..])];
    if n == 1 {
        crate::moe::apply_group(&mut jobs, xq);
    } else {
        crate::moe::apply_group_multi(&mut jobs, xq, n);
    }
    for j in 0..n {
        let src = &big[j * qkvz..(j + 1) * qkvz];
        let mx = &mut mixed[j * cc..(j + 1) * cc];
        let b = &ba[j * 2 * nv..(j + 1) * 2 * nv];
        for g in 0..nkh {
            let sg = &src[g * gsz..(g + 1) * gsz];
            mx[g * ds..(g + 1) * ds].copy_from_slice(&sg[..ds]);
            mx[kd + g * ds..kd + (g + 1) * ds].copy_from_slice(&sg[ds..2 * ds]);
            mx[2 * kd + g * ds * rf..2 * kd + (g + 1) * ds * rf].copy_from_slice(&sg[2 * ds..2 * ds + ds * rf]);
            for r in 0..rf {
                let hh = g * rf + r;
                z[j * d_inner + hh * ds..j * d_inner + (hh + 1) * ds]
                    .copy_from_slice(&sg[2 * ds + ds * rf + r * ds..2 * ds + ds * rf + (r + 1) * ds]);
                let al = b[2 * g * rf + rf + r] + ly.dt_bias[hh];
                let sp = if al > 20.0 { al } else { al.exp().ln_1p() };
                beta[j * nv + hh] = crate::ops::sigmoid(b[2 * g * rf + r]);
                alpha[j * nv + hh] = (sp * ly.a[hh]).exp();
            }
        }
    }
    Ok(())
}

/// bailingmoe3's KDA products for n tokens: separate attn_q, attn_k and attn_v into the convolution's q|k|v order,
/// ssm_f_a into the raw decay gate fx and ssm_g_a into the output gate z; then each token's beta (a f32 dot per value
/// head over its normed row) and its per-channel decays: `exp(lb * sigmoid(a_h (f + dt_bias)))`, one entry per value
/// channel (the state's column the channel decays). lb is negative (kda.gate_lower_bound), so a decays in (0, 1].
#[allow(clippy::too_many_arguments)]
fn kda_products(
    w: &Weights,
    h: &Hparams,
    ly: &RecLayer,
    xq: Q8s,
    xn: &[f32],
    n: usize,
    mixed: &mut [f32],
    z: &mut [f32],
    beta: &mut [f32],
    alpha: &mut [f32],
) -> Result<()> {
    let s = h.ssm.as_ref().unwrap();
    let (dm, ds, nv, d_inner) = (h.d_model as usize, s.ds as usize, s.n_value_heads as usize, s.d_inner as usize);
    let (tq, tk, tv) =
        (w.layer(ly.l, "attn_q.weight")?, w.layer(ly.l, "attn_k.weight")?, w.layer(ly.l, "attn_v.weight")?);
    let (tf, tg) = (w.layer(ly.l, "ssm_f_a.weight")?, w.layer(ly.l, "ssm_g_a.weight")?);
    // each matrix's product is token-major (row r of token t at t*rows + r), so q, k and v land in their own buffers
    // and move into mixed by token
    let (mut mq, mut mk, mut mv) = (
        crate::scratch::buf::<f32>("rec.kdaq", n * d_inner),
        crate::scratch::buf::<f32>("rec.kdak", n * d_inner),
        crate::scratch::buf::<f32>("rec.kdadv", n * d_inner),
    );
    let mut fx = crate::scratch::buf::<f32>("rec.fx", n * d_inner);
    let jobs = &mut [
        (Mat::of(&tq), &mut mq[..]),
        (Mat::of(&tk), &mut mk[..]),
        (Mat::of(&tv), &mut mv[..]),
        (Mat::of(&tf), &mut fx[..]),
        (Mat::of(&tg), &mut z[..]),
    ];
    if n == 1 {
        crate::moe::apply_group(jobs, xq);
    } else {
        crate::moe::apply_group_multi(jobs, xq, n);
    }
    for t in 0..n {
        for part in 0..3 {
            let src = match part {
                0 => &mq[t * d_inner..(t + 1) * d_inner],
                1 => &mk[t * d_inner..(t + 1) * d_inner],
                _ => &mv[t * d_inner..(t + 1) * d_inner],
            };
            mixed[t * conv_width(h) + part * d_inner..][..d_inner].copy_from_slice(src);
        }
        for hh in 0..nv {
            let b = kops::dot_f32(&ly.beta_w[hh * dm..(hh + 1) * dm], &xn[t * dm..(t + 1) * dm]);
            beta[t * nv + hh] = crate::ops::sigmoid(b);
        }
        let (fr, ar) = (&fx[t * d_inner..][..d_inner], &mut alpha[t * d_inner..]);
        for i in 0..d_inner {
            ar[i] = (h.kda_gate_lb * crate::ops::sigmoid(ly.a[i / ds] * (fr[i] + ly.dt_bias[i]))).exp();
        }
    }
    Ok(())
}

/// Whether an item of beta_alpha is 16 heads of a token (qwen4exp on a CPU of kernels::x86_512) and not one.
fn heads16(ly: &RecLayer, nv: usize) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    return ly.hc && nv.is_multiple_of(16) && kernels::x86_512::on();
    #[allow(unreachable_code)]
    {
        let _ = (ly, nv);
        false
    }
}

/// The items beta_alpha takes for one token.
fn ba_items(ly: &RecLayer, nv: usize) -> usize {
    if heads16(ly, nv) { nv / 16 } else { nv }
}

/// Item i = t * nv + h of the betas and decays for n tokens: head h's two f32 dots over token t's normed row (xn holds
/// n rows). Each item makes the same calls on whichever thread runs it, so they can ride along in the products' sweep
/// of the pool.
fn beta_alpha(ly: &RecLayer, xn: &[f32], dm: usize, nv: usize, beta: SyncPtr<f32>, alpha: SyncPtr<f32>, i: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    if heads16(ly, nv) {
        // item i is 16 heads of one token: their sums side by side, then each head's number as below
        let (t, h0) = (i / (nv / 16), i % (nv / 16) * 16);
        let xt = &xn[t * dm..(t + 1) * dm];
        let (mut b, mut al) = ([0.0f32; 16], [0.0f32; 16]);
        crate::hc::x86::f32_rows(&ly.beta_w[h0 * dm..(h0 + 16) * dm], xt, &mut b);
        crate::hc::x86::f32_rows(&ly.alpha_w[h0 * dm..(h0 + 16) * dm], xt, &mut al);
        // SAFETY: item i owns these 16 entries of beta and alpha
        let (bo, ao) = unsafe { (beta.slice(t * nv + h0, 16), alpha.slice(t * nv + h0, 16)) };
        for k in 0..16 {
            let al = al[k] + ly.dt_bias[h0 + k];
            let sp = if al > 20.0 { al } else { (1.0 + al.exp()).ln() };
            bo[k] = crate::ops::sigmoid(b[k]);
            ao[k] = (sp * ly.a[h0 + k]).exp();
        }
        return;
    }
    let (t, hh) = (i / nv, i % nv);
    let xt = &xn[t * dm..(t + 1) * dm];
    // qwen4exp: summed as ggml sums its bf16 matrices, with ggml's softplus, log(1 + exp)
    let dot = if ly.hc { crate::hc::dot_dbl } else { kops::dot_f32 };
    let b = dot(&ly.beta_w[hh * dm..(hh + 1) * dm], xt);
    let al = dot(&ly.alpha_w[hh * dm..(hh + 1) * dm], xt) + ly.dt_bias[hh];
    let sp = if al > 20.0 {
        al
    } else if ly.hc {
        (1.0 + al.exp()).ln()
    } else {
        al.exp().ln_1p()
    };
    // SAFETY: item i owns entry i of beta and alpha
    unsafe {
        beta.slice(i, 1)[0] = crate::ops::sigmoid(b);
        alpha.slice(i, 1)[0] = (sp * ly.a[hh]).exp();
    }
}

/// ssm_out of a token or a pass of a few, run inside rec_core's sweep: the product, its Q8 input (each block is
/// quantised by whichever head item finishes it last) and its output, a row a token.
struct SsmOut<'a> {
    m: crate::moe::PassRows<'a>,
    attq: Q8m<'a>,
    y: &'a mut [f32],
}

/// x += the layer's output for one token, where xn is the token normed and xq is xn as Q8. Where waiting is safe
/// (pool::waits_ok) this takes two sweeps of the pool: the products with the betas and decays; then the convolution
/// with the recurrence, followed by ssm_out (rec_core). Otherwise it takes three, with ssm_out on its own.
pub fn rec_token(
    w: &Weights,
    h: &Hparams,
    ly: &RecLayer,
    st: &mut RecState,
    xn: &[f32],
    xq: Q8s,
    x: &mut [f32],
) -> Result<()> {
    if ly.short {
        return short_block(w, h, ly, st, xq, x, 1);
    }
    let s = h.ssm.as_ref().unwrap();
    let (dm, d_inner, nv) = (h.d_model as usize, s.d_inner as usize, s.n_value_heads as usize);
    let cc = conv_width(h);
    let buf = crate::scratch::buf::<f32>;
    let mut prof = crate::Laps::start(&REC_NS);

    // 1. q|k|v and z, and the betas and alphas (f32 dots, one head per item)
    let (mut mixed, mut z) = (buf("rec.mixed", cc), buf("rec.z", d_inner));
    let (mut beta, mut alpha) = (buf("rec.beta", nv), buf("rec.alpha", n_alpha(h, ly)));
    let (bp, dp) = (SyncPtr::new(&mut beta), SyncPtr::new(&mut alpha));
    if h.next {
        next_products(w, h, ly, xq, 1, &mut mixed, &mut z, &mut beta, &mut alpha)?;
    } else if ly.kda {
        kda_products(w, h, ly, xq, xn, 1, &mut mixed, &mut z, &mut beta, &mut alpha)?;
    } else {
        let (tq, tz) = (w.layer(ly.l, "attn_qkv.weight")?, w.layer(ly.l, "attn_gate.weight")?);
        let jobs = &mut [(Mat::of(&tq), &mut mixed[..]), (Mat::of(&tz), &mut z[..])];
        crate::moe::apply_group_and(jobs, xq, ba_items(ly, nv), &|i| beta_alpha(ly, xn, dm, nv, bp, dp, i));
    }
    prof.lap(0);
    // 2-4. the token's step through the state: the convolution with SiLU and the q/k L2 norms, the recurrence, and the
    // gated norm (rec_core with n = 1: the same calls as a block of one)
    // 5. ssm_out on the quantised heads (inside rec_core's sweep), added to the residual
    let (mut att, mut out) = (buf("rec.att", d_inner), buf("rec.out", dm));
    let mut attq = crate::scratch::q8("rec.attq", d_inner / QK);
    let m = crate::moe::PassRows::new(Mat::of(&w.layer(ly.l, out_w(ly))?), 1);
    let so = SsmOut { m, attq: attq.view_mut(), y: &mut out };
    rec_steps(h, ly, st, &mixed, &z, &beta, &alpha, &mut att, 1, Some(so), &mut prof);
    for i in 0..dm {
        x[i] += out[i];
    }
    Ok(())
}

/// The time spent in each phase of rec_block, and of rec_token's rec_core (TORC_PROF=1).
pub static REC_NS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
pub const REC_PHASES: [&str; 8] = ["qkv+gate+betas", "conv", "-", "gdn+norm", "quant", "ssm_out", "add", "-"];

/// The layer for n tokens in order (a prompt block): the products of all n at once, so each weight row is read once
/// (with the same bits as one at a time), then the steps through the state token by token. xn, xq and x hold n rows
/// each. The result has the same bits as rec_token on each token in turn.
pub fn rec_block(
    w: &Weights,
    h: &Hparams,
    ly: &RecLayer,
    st: &mut RecState,
    xn: &[f32],
    xq: Q8s,
    x: &mut [f32],
    n: usize,
) -> Result<()> {
    if ly.short {
        return short_block(w, h, ly, st, xq, x, n);
    }
    let s = h.ssm.as_ref().unwrap();
    let (dm, d_inner) = (h.d_model as usize, s.d_inner as usize);
    let cc = conv_width(h);
    if ly.hc && !ly.kda && !h.next && !st.log.active && crate::npu::layer_on("rec") && !NO_LAYER.get() {
        // TORC_NPU_LAYER_CHECK=1: each layer's first NPU blocks are run on the CPU path too, from copies of the input
        // and state, and the largest differences printed (a check of the graph, not for timing)
        static CHECK: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| crate::switches::on("TORC_NPU_LAYER_CHECK"));
        let before = CHECK.then(|| (st.clone(), x.to_vec()));
        if rec_npu(w, h, ly, st, xn, x, n)? {
            if let Some((mut st0, mut x0)) = before {
                NO_LAYER.set(true);
                let r = rec_block(w, h, ly, &mut st0, xn, xq, &mut x0, n);
                NO_LAYER.set(false);
                r?;
                let md = |a: &[f32], b: &[f32]| {
                    let (mut d, mut m) = (0f32, 0f32);
                    for (p, q) in a.iter().zip(b) {
                        d = d.max((p - q).abs());
                        m = m.max(q.abs());
                    }
                    (d, m)
                };
                let f32s = |s: &RecState| {
                    // SAFETY: the f32 state, 4-aligned (rec_npu checked)
                    unsafe { std::slice::from_raw_parts(s.ssm.as_ptr() as *const f32, s.ssm.len() / 2) }.to_vec()
                };
                let (dx, mx) = md(x, &x0);
                let (dc, mc) = md(&st.conv, &st0.conv);
                let (ds, ms) = md(&f32s(st), &f32s(&st0));
                eprintln!(
                    "npu layer check: layer {} rows {n}: output diff {dx:.3e} of {mx:.3e}, window {dc:.3e} of {mc:.3e}, state {ds:.3e} of {ms:.3e}",
                    ly.l
                );
            }
            return Ok(());
        }
    }
    let mut prof = crate::Laps::start(&REC_NS);
    let mut mixed = crate::scratch::buf::<f32>("rec.mixed", n * cc);
    let mut z = crate::scratch::buf::<f32>("rec.z", n * d_inner);
    // the products and the betas and decays (one item per token and head) in one sweep of the pool
    let nv = s.n_value_heads as usize;
    let mut beta = crate::scratch::buf::<f32>("rec.beta", n * nv);
    let mut alpha = crate::scratch::buf::<f32>("rec.alpha", n * n_alpha(h, ly));
    let (bp, dp) = (SyncPtr::new(&mut beta), SyncPtr::new(&mut alpha));
    let bd = |i: usize| beta_alpha(ly, xn, dm, nv, bp, dp, i);
    if h.next {
        next_products(w, h, ly, xq, n, &mut mixed, &mut z, &mut beta, &mut alpha)?;
    } else if ly.kda {
        kda_products(w, h, ly, xq, xn, n, &mut mixed, &mut z, &mut beta, &mut alpha)?;
    } else {
        let (tq, tz) = (w.layer(ly.l, "attn_qkv.weight")?, w.layer(ly.l, "attn_gate.weight")?);
        let mut jobs = [(Mat::of(&tq), &mut mixed[..]), (Mat::of(&tz), &mut z[..])];
        if crate::npu::apply(&mut jobs, xn, n) {
            crate::pool::par_for(n * ba_items(ly, nv), &bd);
        } else {
            crate::moe::apply_group_multi_and(&mut jobs, xq, n, n * ba_items(ly, nv), &bd);
        }
    }
    prof.lap(0);
    let mut att = crate::scratch::buf::<f32>("rec.att", n * d_inner);
    let nbi = d_inner / QK;
    let mut out = crate::scratch::buf::<f32>("rec.out", n * dm);
    let tout = w.layer(ly.l, out_w(ly))?;
    let mut jobs = [(Mat::of(&tout), &mut out[..])];
    if crate::pool::few(n) && !crate::npu::takes(&[], n) {
        // a pass of a few: ssm_out in the steps' own sweep, as for one token
        let mut attq = crate::scratch::q8("rec.attq", n * nbi);
        let so = SsmOut { m: crate::moe::PassRows::new(jobs[0].0, n), attq: attq.view_mut(), y: &mut *jobs[0].1 };
        rec_steps(h, ly, st, &mixed, &z, &beta, &alpha, &mut att, n, Some(so), &mut prof);
        prof.lap(5);
        crate::attn::add_rows(x, &out, dm);
        prof.lap(6);
        return Ok(());
    }
    rec_steps(h, ly, st, &mixed, &z, &beta, &alpha, &mut att, n, None, &mut prof);
    if !crate::npu::apply(&mut jobs, &att, n) {
        let mut attq = crate::scratch::q8("rec.attq", n * nbi);
        let quant = if ly.hc { kops::q8k_quantize_gg } else { kops::q8k_quantize };
        let qp = crate::pool::Q8Ptr::new(attq.view_mut());
        let row = |t: usize| &att[t * d_inner..(t + 1) * d_inner];
        // SAFETY: item t owns row t's blocks
        crate::pool::par_rows(n, &|t| quant(row(t), unsafe { qp.slice(t * nbi, nbi) }));
        prof.lap(4);
        crate::moe::apply_group_multi(&mut jobs, attq.view(), n);
    }
    prof.lap(5);
    crate::attn::add_rows(x, &out, dm);
    prof.lap(6);
    Ok(())
}

/// rec_block for rows of several sequences: run r is `lens[r]` consecutive tokens of the sequence whose state is
/// `sts[r]`, the runs one after another in the rows. The layer's products run over all the rows at once, so its
/// weights are read once for them; each run's convolution and recurrence then step its own state, as a block of that
/// run alone on that state would (rec_steps). The plain DeltaNet layer on the CPU: not KDA, not Qwen3-Next's and not
/// LFM2's convolution, which get an error.
#[allow(clippy::too_many_arguments)]
pub fn rec_runs(
    w: &Weights,
    h: &Hparams,
    ly: &RecLayer,
    sts: &mut [&mut RecState],
    lens: &[usize],
    xn: &[f32],
    xq: Q8s,
    x: &mut [f32],
) -> Result<()> {
    let n: usize = lens.iter().sum();
    if ly.short || ly.kda || h.next || n == 0 || lens.len() != sts.len() || lens.contains(&0) {
        return err("rows of several sequences: not for this layer");
    }
    let s = h.ssm.as_ref().unwrap();
    let (dm, d_inner) = (h.d_model as usize, s.d_inner as usize);
    let cc = conv_width(h);
    let mut prof = crate::Laps::start(&REC_NS);
    let mut mixed = crate::scratch::buf::<f32>("rec.mixed", n * cc);
    let mut z = crate::scratch::buf::<f32>("rec.z", n * d_inner);
    let nv = s.n_value_heads as usize;
    let na = n_alpha(h, ly);
    let mut beta = crate::scratch::buf::<f32>("rec.beta", n * nv);
    let mut alpha = crate::scratch::buf::<f32>("rec.alpha", n * na);
    {
        let (bp, dp) = (SyncPtr::new(&mut beta), SyncPtr::new(&mut alpha));
        let bd = |i: usize| beta_alpha(ly, xn, dm, nv, bp, dp, i);
        let (tq, tz) = (w.layer(ly.l, "attn_qkv.weight")?, w.layer(ly.l, "attn_gate.weight")?);
        let mut jobs = [(Mat::of(&tq), &mut mixed[..]), (Mat::of(&tz), &mut z[..])];
        crate::moe::apply_group_multi_and(&mut jobs, xq, n, n * ba_items(ly, nv), &bd);
    }
    prof.lap(0);
    let mut att = crate::scratch::buf::<f32>("rec.att", n * d_inner);
    let mut a = 0;
    for (st, &k) in sts.iter_mut().zip(lens) {
        let b = a + k;
        rec_steps(
            h,
            ly,
            st,
            &mixed[a * cc..b * cc],
            &z[a * d_inner..b * d_inner],
            &beta[a * nv..b * nv],
            &alpha[a * na..b * na],
            &mut att[a * d_inner..b * d_inner],
            k,
            None,
            &mut prof,
        );
        a = b;
    }
    let nbi = d_inner / QK;
    let mut out = crate::scratch::buf::<f32>("rec.out", n * dm);
    let tout = w.layer(ly.l, out_w(ly))?;
    let mut jobs = [(Mat::of(&tout), &mut out[..])];
    let mut attq = crate::scratch::q8("rec.attq", n * nbi);
    let quant = if ly.hc { kops::q8k_quantize_gg } else { kops::q8k_quantize };
    let qp = crate::pool::Q8Ptr::new(attq.view_mut());
    let row = |t: usize| &att[t * d_inner..(t + 1) * d_inner];
    // SAFETY: item t owns row t's blocks
    crate::pool::par_rows(n, &|t| quant(row(t), unsafe { qp.slice(t * nbi, nbi) }));
    prof.lap(4);
    crate::moe::apply_group_multi(&mut jobs, attq.view(), n);
    prof.lap(5);
    for (xr, o) in x.chunks_exact_mut(dm).zip(out.chunks_exact(dm)) {
        for i in 0..dm {
            xr[i] += o[i];
        }
    }
    prof.lap(6);
    Ok(())
}

thread_local! {
    /// set while TORC_NPU_LAYER_CHECK runs the CPU path of a block the NPU has just run
    static NO_LAYER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// TORC_NPU_LAYER=rec: the whole layer for n rows on the NPU as one graph (tiers/npu.rs rec_layer), x += its output.
/// Ok(false), with nothing changed, when the NPU does not take it (then the CPU path runs). qwen4exp only: the f32
/// state, sigmoid-gated norm and the products as llama.cpp's builder has them.
#[allow(clippy::too_many_arguments)]
fn rec_npu(
    w: &Weights,
    h: &Hparams,
    ly: &RecLayer,
    st: &mut RecState,
    xn: &[f32],
    x: &mut [f32],
    n: usize,
) -> Result<bool> {
    let dm = h.d_model as usize;
    let Some((mats, spec, ssm)) = rec_spec(w, h, ly, st)? else { return Ok(false) };
    let mut prof = crate::Laps::start(&REC_NS);
    let mut out = crate::scratch::buf::<f32>("rec.out", n * dm);
    // SAFETY: out holds n x dm (ssm_out's rows); the tables live in the layer (and the taps for the process); ssm is
    // the state's f32 view (rec_spec)
    if !unsafe { crate::npu::rec_layer(mats, spec, xn, dm, n, &mut out, &mut st.conv, &mut *ssm) } {
        return Ok(false);
    }
    prof.lap(3);
    for (xr, o) in x.chunks_exact_mut(dm).zip(out.chunks_exact(dm)) {
        for i in 0..dm {
            xr[i] += o[i];
        }
    }
    prof.lap(6);
    Ok(true)
}

/// A DeltaNet layer started on the NPU (rec_npu_begin): its output rows, which rec_npu_finish adds to x. Dropped
/// without that, it waits for the graph (before `out` goes, since a struct's fields are dropped in order).
pub struct RecPending {
    graph: crate::npu::Started,
    out: Vec<f32>,
    dm: usize,
}

/// TORC_NPU_PIPE: the layer for n rows started on the NPU, to run while this thread does other work; the state is the
/// NPU's until rec_npu_finish. None when the NPU does not take it (nothing started: run rec_block instead).
pub fn rec_npu_begin(
    w: &Weights,
    h: &Hparams,
    ly: &RecLayer,
    st: &mut RecState,
    xn: &[f32],
    n: usize,
) -> Result<Option<RecPending>> {
    if !(ly.hc && !ly.kda && !ly.short && !h.next && !st.log.active && crate::npu::layer_on("rec")) {
        return Ok(None);
    }
    let dm = h.d_model as usize;
    let Some((mats, spec, ssm)) = rec_spec(w, h, ly, st)? else { return Ok(None) };
    let mut out = vec![0f32; n * dm];
    // SAFETY: out, st.conv and the state stay where they are until rec_npu_finish (the caller holds st and the
    // pending block, and changes neither in between); the tables live in the layer
    let started = unsafe { crate::npu::rec_begin(mats, spec, xn, dm, n, &mut out, &mut st.conv, &mut *ssm) };
    Ok(started.then(|| RecPending { graph: crate::npu::layer_started(), out, dm }))
}

/// TORC_NPU_LAYER=hcl (with TORC_NPU_PIPE): the layer started on the NPU with its two mixes in the graph. res (n x hc
/// x d_model streams) goes in and, at rec_npu_finish_hcl, comes back after the mixer's part; mixed1 (n x d_model) and
/// inj1 (n x hc) get the experts' mix and its inject product. With res_out, a place for the same rows in the memory
/// shared with the NPU (npu::arena), the streams come out there and res stays as it was. mix0 and mix1 are (down, up,
/// inject addresses, norm) of the layer's two mixers. False when the NPU does not take it (nothing started).
///
/// # Safety
/// res, mixed1 and inj1 hold n rows each and stay valid and untouched until rec_npu_finish_hcl; the norms live in the
/// model.
#[allow(clippy::too_many_arguments)]
pub unsafe fn rec_hcl_begin(
    w: &Weights,
    h: &Hparams,
    ly: &RecLayer,
    st: &mut RecState,
    mix0: ([usize; 3], *const f32),
    mix1: ([usize; 3], *const f32),
    res: &mut [f32],
    res_out: Option<*mut f32>,
    mixed1: &mut [f32],
    inj1: &mut [f32],
    n: usize,
    dense: Option<(usize, &mut [f32], [usize; 3], &mut [f32])>,
) -> Result<bool> {
    if !(ly.hc && !ly.kda && !ly.short && !h.next && !st.log.active) {
        return Ok(false);
    }
    let (dm, hc) = (h.d_model as usize, h.hc as usize);
    if res.len() < n * hc * dm || mixed1.len() < n * dm || inj1.len() < n * hc {
        return Ok(false);
    }
    let Some((mats, spec, ssm)) = rec_spec(w, h, ly, st)? else { return Ok(false) };
    let args = crate::npu::HcArgs {
        m0: mix0.0,
        m1: mix1.0,
        norm0: mix0.1,
        norm1: mix1.1,
        dm,
        hc,
        res: res.as_mut_ptr(),
        res_out: res_out.unwrap_or(std::ptr::null_mut()),
        mixed1: mixed1.as_mut_ptr(),
        inj1: inj1.as_mut_ptr(),
        router: 0,
        logits: std::ptr::null_mut(),
        shared: [0; 3],
        shared_y: std::ptr::null_mut(),
    };
    // TORC_NPU_LAYER=moe: the router (its logits, n x experts) and the shared expert (n x dm) on mixed1 in the graph
    let mut args = args;
    if let Some((router, logits, shared, shared_y)) = dense {
        if shared_y.len() < n * dm {
            return Ok(false);
        }
        args.router = router;
        args.logits = logits.as_mut_ptr();
        args.shared = shared;
        args.shared_y = shared_y.as_mut_ptr();
    }
    // SAFETY: by this function's contract; st.conv and the state stay put until the finish (rec_spec's view)
    Ok(unsafe { crate::npu::hcl_begin(mats, spec, args, n, &mut st.conv, &mut *ssm) })
}

/// Waits for the layer rec_hcl_begin started (its outputs land where the begin said). False if it did not run: then
/// nothing was written and the caller runs the layer's steps on the CPU.
pub fn rec_npu_finish_hcl(graph: crate::npu::Started) -> bool {
    let mut prof = crate::Laps::start(&REC_NS);
    let ok = graph.finish();
    prof.lap(3);
    ok
}

/// Waits for the layer rec_npu_begin started and adds its output to x (n x d_model). False if it did not run: then
/// the state is as it was before the begin, and the caller runs rec_block.
pub fn rec_npu_finish(p: RecPending, x: &mut [f32]) -> bool {
    let mut prof = crate::Laps::start(&REC_NS);
    if !p.graph.finish() {
        return false;
    }
    prof.lap(3);
    for (xr, o) in x.chunks_exact_mut(p.dm).zip(p.out.chunks_exact(p.dm)) {
        for i in 0..p.dm {
            xr[i] += o[i];
        }
    }
    prof.lap(6);
    true
}

/// CpuMul's product: each row of x quantised as the CPU's own path does, times the matrix.
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), any(windows, target_os = "linux")))]
fn cpu_mul(m: &kernels::npu::CpuMul, x: &[f32], y: &mut [f32]) {
    // SAFETY: rec_spec's matrix, which lives as long as the model
    let data = unsafe { std::slice::from_raw_parts(m.w, m.bytes) };
    let mat = Mat { ty: m.ty, rows: m.rows, cols: m.cols, data };
    let mut q = kernels::Q8::new(m.cols / QK);
    for (x, y) in x.chunks_exact(m.cols).zip(y.chunks_exact_mut(m.rows)) {
        kops::q8k_quantize_gg(x, q.view_mut());
        mat.apply(q.view(), y);
    }
}

/// A layer's matrix for the check of the NPU's product with it (kernels::npu's right); None with TORC_NPU_CHECK=0.
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), any(windows, target_os = "linux")))]
pub fn cpu_check(w: &Weights, l: u32, name: &str) -> Option<kernels::npu::CpuMul> {
    w.layer(l, name).ok().filter(|_| !crate::switches::is("TORC_NPU_CHECK", "0")).map(|t| {
        let m = Mat::of(&t);
        let (w, bytes) = (m.data.as_ptr(), m.data.len());
        kernels::npu::CpuMul { ty: m.ty, w, bytes, rows: m.rows, cols: m.cols, mul: cpu_mul }
    })
}

/// The NPU layer's matrices (mapped addresses), shape and tables, and the state's f32 view; None when the state is not
/// the f32 one rec_core keeps for qwen4exp.
#[allow(clippy::type_complexity)]
fn rec_spec(
    w: &Weights,
    h: &Hparams,
    ly: &RecLayer,
    st: &mut RecState,
) -> Result<Option<([usize; 5], crate::npu::RecSpec, *mut [f32])>> {
    let s = h.ssm.as_ref().unwrap();
    let (ds, nv, nk, dc) = (s.ds as usize, s.n_value_heads as usize, s.n_key_heads as usize, s.d_conv as usize);
    let cc = conv_width(h);
    // the taps as the file holds them, [channel][tap]: made once from conv_taps ([tap][channel]) and kept for the
    // process, since the NPU finds its copy by this address
    static CT: std::sync::Mutex<Vec<(usize, Box<[f32]>)>> = std::sync::Mutex::new(Vec::new());
    let ct = {
        let mut ct = CT.lock().unwrap_or_else(|p| p.into_inner());
        let key = ly.conv_taps.as_ptr() as usize;
        match ct.iter().find(|(k, _)| *k == key) {
            Some((_, b)) => b.as_ptr(),
            None => {
                let mut b = vec![0f32; dc * cc].into_boxed_slice();
                for ch in 0..cc {
                    for i in 0..dc {
                        b[ch * dc + i] = ly.conv_taps[i * cc + ch];
                    }
                }
                let p = b.as_ptr();
                ct.push((key, b));
                p
            }
        }
    };
    let addr = |name: &str| w.layer(ly.l, name).map(|t| t.data.as_ptr() as usize);
    let mats = [
        addr("attn_qkv.weight")?,
        addr("attn_gate.weight")?,
        addr("ssm_beta.weight")?,
        addr("ssm_alpha.weight")?,
        addr(out_w(ly))?,
    ];
    let spec = crate::npu::RecSpec {
        conv_w: ct,
        dt: ly.dt_bias.as_ptr(),
        a: ly.a.as_ptr(),
        norm: ly.norm_w.as_ptr(),
        taps: dc,
        channels: cc,
        ds,
        nk,
        nv,
        eps: h.eps,
        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), any(windows, target_os = "linux")))]
        cpu: cpu_check(w, ly.l, "attn_qkv.weight"),
    };
    if st.conv.len() < (dc - 1) * cc || st.ssm.len() < 2 * nv * ds * ds || !(st.ssm.as_ptr() as usize).is_multiple_of(4)
    {
        return Ok(None);
    }
    // the f32 state is held as pairs of u16 in a 4-aligned buffer (checked above, as rec_core asserts)
    let ssm = std::ptr::slice_from_raw_parts_mut(st.ssm.as_mut_ptr() as *mut f32, nv * ds * ds);
    Ok(Some((mats, spec, ssm)))
}

/// The n tokens' steps through the state, from their products, betas and decays (rec_core), logged when a revertible
/// block is open. mixed, z and att hold n rows each; beta and alpha hold n x n_value_heads.
#[allow(clippy::too_many_arguments)]
fn rec_steps(
    h: &Hparams,
    ly: &RecLayer,
    st: &mut RecState,
    mixed: &[f32],
    z: &[f32],
    beta: &[f32],
    alpha: &[f32],
    att: &mut [f32],
    n: usize,
    out: Option<SsmOut>,
    prof: &mut crate::Laps,
) {
    let cc = conv_width(h);
    let RecState { conv, ssm, log: lg } = st;
    if !lg.active {
        rec_core(h, ly, None, conv, None, ssm, mixed, z, beta, alpha, att, n, out, prof);
        return;
    }
    lg.mixed.extend_from_slice(&mixed[..n * cc]);
    lg.beta.extend_from_slice(beta);
    lg.alpha.extend_from_slice(alpha);
    lg.n += n;
    if std::mem::replace(&mut lg.live, true) {
        // a later call of the block: work on the tip in place
        rec_core(h, ly, None, &mut lg.conv, None, &mut lg.ssm, mixed, z, beta, alpha, att, n, out, prof);
    } else {
        // the block's first call: from the base into the tip
        rec_core(
            h,
            ly,
            Some(&conv[..]),
            &mut lg.conv,
            Some(&ssm[..]),
            &mut lg.ssm,
            mixed,
            z,
            beta,
            alpha,
            att,
            n,
            out,
            prof,
        );
    }
}

/// The convolution, the state's new window, and the recurrence with the gated norm, for n tokens in order, from their
/// q|k|v rows, betas and decays (the second half of rec_steps, and also the replay of a rolled-back block). The state
/// is read from conv_src / ssm_src when they are given (a revertible block's base) and the new state is written to conv
/// / ssm (its tip); otherwise conv / ssm are read and written in place. The values are the same either way. With out
/// (one token, or a few), ssm_out runs on att in the same sweep.
#[allow(clippy::too_many_arguments)]
fn rec_core(
    h: &Hparams,
    ly: &RecLayer,
    conv_src: Option<&[f32]>,
    conv: &mut [f32],
    ssm_src: Option<&[u16]>,
    ssm: &mut [u16],
    mixed: &[f32],
    z: &[f32],
    beta: &[f32],
    alpha: &[f32],
    att: &mut [f32],
    n: usize,
    out: Option<SsmOut>,
    prof: &mut crate::Laps,
) {
    let s = h.ssm.as_ref().unwrap();
    let (ds, nv, nkh) = (s.ds as usize, s.n_value_heads as usize, s.n_key_heads as usize);
    let (kd, dc, d_inner) = (nkh * ds, s.d_conv as usize, s.d_inner as usize);
    let cc = conv_width(h);
    let eps = h.eps;
    assert!(nv % nkh == 0 && ds % MIN_ROWS == 0 && dc >= 1);
    use std::sync::atomic::{AtomicUsize, Ordering};
    let scale = 1.0f32 / (ds as f32).sqrt();
    // One sweep of the pool in stages (pool::par_stages). Stage 1, one item per key head g, its tokens in order: the
    // convolution of q and k for g and of v for each value head that reads g (g, g + n_key_heads, ..), then the window
    // shift of those channels (only this item reads or writes them). Stage 2, one item per (value head, rec_rows rows
    // of its state): the rows' recurrence steps for the n tokens, and the head's last item to finish runs the head's
    // gated norms. Stage 3 (one token or a few): ssm_out. Every value comes from the same calls on the same inputs as
    // if a value head's convolution, steps and norm ran in one item (the rows are independent), so the bits are the
    // same. The rows are split over threads because one head can be far slower than the rest: an alpha near 0 makes its
    // products denormal, and on x86 every one of them is a microcode assist.
    let mut cv = crate::scratch::buf::<f32>("rec.qkv", n * cc);
    let cw = &ly.conv_taps;
    let wp = SyncPtr::new(conv);
    // the window to read: the base when it is given, else conv itself (each item reads and then rewrites only its own
    // channels' rows)
    let stc = SyncPtr(conv_src.map_or(wp.0, |s| s.as_ptr().cast_mut()));
    // entry k of the sequence [window rows 0..dc - 1, mixed_0, mixed_1, ..], for channels c0..c0 + ds. Token t's window
    // is the sequence from t on, as a token step shifts it. The branch is per row rather than per element, so the loops
    // below run over contiguous channels and vectorise; each channel's steps are unchanged
    let seq = |k: usize, c0: usize| -> &[f32] {
        if k + 1 < dc {
            // SAFETY: row k < dc - 1 of the window (dc - 1 rows of cc channels); only the item owning channels
            // c0..c0 + ds writes them, and only after its last read
            unsafe { std::slice::from_raw_parts(stc.at(k * cc + c0), ds) }
        } else {
            &mixed[(k + 1 - dc) * cc + c0..][..ds]
        }
    };
    let cp = SyncPtr::new(&mut cv);
    // token t's causal convolution of channels c0..c0 + ds (s = win0 * w0, then fused steps) with SiLU, then, for q and
    // k, its L2 norm, into row t of cv
    let conv_head = |t: usize, c0: usize| {
        // SAFETY: channels c0..c0 + ds of row t belong to the item of their key head
        let out = unsafe { cp.slice(t * cc + c0, ds) };
        for ((o, &s), &w) in out.iter_mut().zip(seq(t, c0)).zip(&cw[c0..c0 + ds]) {
            *o = s * w;
        }
        for i in 1..dc {
            for ((o, &s), &w) in out.iter_mut().zip(seq(t + i, c0)).zip(&cw[i * cc + c0..i * cc + c0 + ds]) {
                *o = s.mul_add(w, *o);
            }
        }
        for e in out.iter_mut() {
            *e = silu(*e);
        }
        if c0 < 2 * kd {
            let inv = 1.0 / (sumsq8(out) + eps).sqrt();
            for e in out.iter_mut() {
                *e *= inv;
            }
        }
    };
    // the window after the block, for channels c0..c0 + ds: the last dc - 1 entries of the sequence. In place, row r
    // takes row n + r > r, so working upwards never reads a row that has already been written
    let shift = |c0: usize| {
        for r in 0..dc - 1 {
            let from = seq(n + r, c0).as_ptr();
            // SAFETY: this item's channels of row r; the source is a later row, the base, or mixed
            unsafe { std::ptr::copy_nonoverlapping(from, wp.at(r * cc + c0), ds) };
        }
    };
    // the value heads that read key head g: g, g + n_key_heads, .. (qwen35moe), or g rf .. g rf + rf - 1 (qwen3next)
    let rf = nv / nkh;
    let convs = |g: usize| {
        let vh = if h.next { (g * rf..(g + 1) * rf).step_by(1) } else { (g..nv).step_by(nkh) };
        for t in 0..n {
            conv_head(t, g * ds);
            conv_head(t, kd + g * ds);
            for hh in vh.clone() {
                conv_head(t, 2 * kd + hh * ds);
            }
        }
        shift(g * ds);
        shift(kd + g * ds);
        for hh in vh {
            shift(2 * kd + hh * ds);
        }
    };
    // the u16 elements per state number: 1 (fp16), or 2 (qwen4exp's f32)
    static GDN_CHUNK: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| crate::switches::num("TORC_GDN_CHUNK").unwrap_or(0).min(64));
    let f32s = ly.hc || *REC_F32;
    let el = if f32s { 2 } else { 1 };
    assert!(!f32s || (ssm.as_ptr() as usize).is_multiple_of(4), "f32 DeltaNet state not 4-aligned");
    let (mp, ap) = (SyncPtr::new(ssm), SyncPtr::new(att));
    let rows = rec_rows(ds, nv);
    let rb = ds / rows;
    let rows_left: Vec<AtomicUsize> = (0..nv).map(|_| AtomicUsize::new(rb)).collect();
    // with ssm_out: each Q8 block of a token's output counts down the heads that write it, and the head that
    // finishes it last quantises it (the same call on the same values as quantising the whole row at once, since blocks
    // are quantised independently)
    let nb = d_inner / QK;
    let heads_of = |b: usize| (0..nv).filter(|&hh| hh * ds < (b + 1) * QK && b * QK < (hh + 1) * ds).count();
    let left: Vec<AtomicUsize> =
        (0..if out.is_some() { n * nb } else { 0 }).map(|b| AtomicUsize::new(heads_of(b % nb))).collect();
    let (qp, yp, wo) = match out {
        Some(o) => (crate::pool::Q8Ptr::new(o.attq), SyncPtr::new(o.y), Some(o.m)),
        None => (crate::pool::Q8Ptr::null(), SyncPtr(std::ptr::null_mut()), None),
    };
    let steps = |i: usize| {
        // item i: value head vh, its band of `rows` state rows from r0, and the key head that value head reads
        let vh = i / rb;
        let r0 = (i - vh * rb) * rows;
        let kh = if h.next { vh / rf } else { vh % nkh };
        // SAFETY: the item owns these state rows and these rows of the head's outputs, and cv is complete (stage 1)
        let m = unsafe { mp.slice((vh * ds + r0) * ds * el, rows * ds * el) };
        let src_rows = ssm_src.map(|src| &src[(vh * ds + r0) * ds * el..(vh * ds + r0 + rows) * ds * el]);
        if let (Some(src), false) = (src_rows, f32s) {
            // copy on first write: the rows' base goes into the tip, then their steps run there
            m.copy_from_slice(src);
        }
        // SAFETY: the convolution's n rows of cc channels are complete (stage 1 ran before this stage) and only read
        // now
        let cv = unsafe { std::slice::from_raw_parts(cp.at(0), n * cc) };
        let mut t0 = 0;
        if ly.kda && !f32s {
            let chunk = *GDN_CHUNK;
            while chunk >= 2 && t0 + chunk <= n {
                kernels::gdn_chunk_kda(
                    m,
                    &cv[t0 * cc + kh * ds..],
                    &cv[t0 * cc + kd + kh * ds..],
                    &cv[t0 * cc + 2 * kd + vh * ds + r0..],
                    &alpha[t0 * d_inner + vh * ds..],
                    &beta[t0 * nv + vh..],
                    // SAFETY: the item owns outputs r0..r0 + rows of value head vh for every token, and the kernel
                    // holds one token's at a time
                    |t| unsafe { ap.slice((t0 + t) * d_inner + vh * ds + r0, rows) },
                    scale,
                    chunk,
                    ds,
                    cc,
                    cc,
                    d_inner,
                    rows,
                    nv,
                );
                t0 += chunk;
            }
        }
        // TORC_REC_SIGMA=1 (qwen4exp's f32 state, blocks of SIGMA_MIN+ tokens): the state held as sigma x S' across the
        // block (kernels::delta_rule_f32_sigma: one pass a token where the plain step makes two), back to the plain S
        // at the block's end. A rounding-level change; off by default.
        // Only a prompt's blocks: the scaled state rounds differently from the plain step, so on short blocks a reply's
        // bits would depend on how its tokens fall into the drafts' verify passes, whose sizes the planner picks from
        // timings, and the same request could give another reply each time. A reply's passes take the plain step
        // whatever their size
        const SIGMA_MIN: usize = 32;
        static SIGMA: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| crate::switches::on("TORC_REC_SIGMA"));
        if f32s && *SIGMA && n >= SIGMA_MIN && !ly.kda {
            // SAFETY: as below (4-aligned, rows * ds f32s; the base, when given, is the state's twin)
            let m32 = unsafe { std::slice::from_raw_parts_mut(m.as_mut_ptr() as *mut f32, rows * ds) };
            let s32 = src_rows.map(|s| {
                // SAFETY: the base is the state's twin: 4-aligned, the same rows * ds f32s
                unsafe { std::slice::from_raw_parts(s.as_ptr() as *const f32, rows * ds) }
            });
            let (mut cp, mut cn) = (vec![0f32; rows], vec![0f32; rows]);
            let mut sigma = 1.0f32;
            let mut kp: &[f32] = &cv[kd + kh * ds..kd + (kh + 1) * ds];
            for t in 0..n {
                let row = &cv[t * cc..(t + 1) * cc];
                let (q, k) = (&row[kh * ds..(kh + 1) * ds], &row[kd + kh * ds..kd + (kh + 1) * ds]);
                let v = &row[2 * kd + vh * ds + r0..][..rows];
                // SAFETY: the item owns outputs r0..r0 + rows of value head vh for every token
                let o = unsafe { ap.slice(t * d_inner + vh * ds + r0, rows) };
                // a decay that would take sigma below 1e-6 is folded into S' this token, and sigma restarts at 1
                let s1 = sigma * alpha[t * nv + vh];
                let (fold, sg) = if s1 < 1e-6 { (s1, 1.0) } else { (1.0, s1) };
                let kq: f32 = k.iter().zip(q).map(|(a, b)| a * b).sum();
                let src = if t == 0 { s32 } else { None };
                kernels::delta_rule_f32_sigma(
                    src,
                    m32,
                    kp,
                    &cp,
                    fold,
                    q,
                    k,
                    v,
                    beta[t * nv + vh],
                    sg,
                    kq,
                    scale,
                    o,
                    &mut cn,
                    ds,
                );
                std::mem::swap(&mut cp, &mut cn);
                sigma = sg;
                kp = k;
            }
            kernels::delta_rule_f32_sigma_end(m32, kp, &cp, sigma, ds);
            t0 = n;
        }
        for t in t0..n {
            let row = &cv[t * cc..(t + 1) * cc];
            let (q, k) = (&row[kh * ds..(kh + 1) * ds], &row[kd + kh * ds..kd + (kh + 1) * ds]);
            let v = &row[2 * kd + vh * ds + r0..][..rows];
            // SAFETY: the item owns outputs r0..r0 + rows of value head vh for every token
            let o = unsafe { ap.slice(t * d_inner + vh * ds + r0, rows) };
            if f32s {
                // SAFETY: the buffer is 4-aligned (asserted), and these rows are rows * ds f32s (2 u16 each)
                let m32 = unsafe { std::slice::from_raw_parts_mut(m.as_mut_ptr() as *mut f32, rows * ds) };
                // a tip's first step reads the base and writes the tip, with no copy first
                let s32 = (t == 0).then_some(src_rows).flatten().map(|s| {
                    // SAFETY: the base buffer is the state's twin (4-aligned, with the same rows)
                    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const f32, rows * ds) }
                });
                kernels::delta_rule_f32(s32, m32, q, k, v, alpha[t * nv + vh], beta[t * nv + vh], scale, o, ds);
            } else if ly.kda {
                // the decay is this head's channels of the token's per-channel vector
                kernels::delta_rule_h_kda(
                    m,
                    q,
                    k,
                    v,
                    &alpha[t * d_inner + vh * ds..][..ds],
                    beta[t * nv + vh],
                    scale,
                    o,
                    ds,
                );
            } else {
                gdn_head(m, q, k, v, alpha[t * nv + vh], beta[t * nv + vh], scale, o, ds);
            }
        }
        // AcqRel: the head's other rows become visible to whichever item runs its norms
        if rows_left[vh].fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        for t in 0..n {
            // the gated RMS norm: (o * sc) * w * silu(z) SAFETY: every item of head vh is done, and only this one
            // touches its outputs now
            let o = unsafe { ap.slice(t * d_inner + vh * ds, ds) };
            let zz = &z[t * d_inner + vh * ds..t * d_inner + (vh + 1) * ds];
            if ly.hc || ly.kda {
                // qwen4exp (and KDA): rms_norm, then * sigmoid(z)
                crate::ops::rms_norm_inplace(o, &ly.norm_w[..ds], eps);
                crate::ops::gate(o, zz);
                continue;
            }
            let sc = 1.0 / (sumsq8(o) / ds as f32 + eps).sqrt();
            for ((e, &w), &zi) in o.iter_mut().zip(&ly.norm_w[..ds]).zip(zz) {
                *e = (*e * sc * w) * silu(zi);
            }
        }
        for t in 0..if wo.is_some() { n } else { 0 } {
            for b in vh * ds / QK..((vh + 1) * ds).div_ceil(QK) {
                let b = t * nb + b;
                // AcqRel: the other heads' outputs in this block become visible to whichever item quantises it
                if left[b].fetch_sub(1, Ordering::AcqRel) == 1 {
                    // SAFETY: every head writing block b is done, and only this item touches attq[b] (d_inner is a
                    // whole number of blocks, so token t's blocks follow token t - 1's)
                    let (a, y) = unsafe { (&*ap.slice(b * QK, QK), qp.slice(b, 1)) };
                    if ly.hc { kops::q8k_quantize_gg(a, y) } else { kops::q8k_quantize(a, y) }
                }
            }
        }
    };
    match &wo {
        // with TORC_PROF the two stages run as two sweeps, so the convolution and the steps are timed apart
        None if prof.on() => {
            crate::pool::par_for(nkh, &convs);
            prof.lap(1);
            crate::pool::par_for(nv * rb, &steps);
        }
        None => crate::pool::par_stages(&[(nkh, &convs), (nv * rb, &steps)]),
        // ssm_out's row chunks, once every head (and so every block) is done
        Some(m) => {
            let (packs, rows) = m.items();
            crate::pool::par_stages_dynamic(&[
                Stage::new(nkh, &convs),
                Stage::new(nv * rb, &steps),
                // SAFETY (both): attq is complete and no longer written (the stage before is done); the one packing
                // item comes before every product, and item i owns its rows
                Stage::new(packs, &|_| unsafe { m.pack(qp.part(0, n * nb)) }),
                Stage::reading(rows, &|i| unsafe { m.rows(i, qp.part(0, n * nb), yp) }, &|i| m.reads(i)),
            ])
        }
    }
    prof.lap(3);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 16 heads an item (beta_alpha on a CPU of kernels::x86_512) give each head the numbers it gets alone.
    #[test]
    fn heads_by_sixteen_same_bits() {
        let (dm, nv, n) = (100usize, 32usize, 3usize);
        let mut s = 0x6b0a_2026_1223u64;
        let mut v = |n: usize, k: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s >> 40) as f32 / 8388608.0 - 1.0) * k
                })
                .collect()
        };
        let (beta_w, alpha_w, dt_bias, a) = (v(nv * dm, 0.3), v(nv * dm, 0.6), v(nv, 25.0), v(nv, 1.0));
        let ly = RecLayer {
            l: 0,
            conv_taps: Vec::new(),
            dt_bias,
            a,
            beta_w,
            alpha_w,
            norm_w: Vec::new(),
            hc: true,
            short: false,
            kda: false,
        };
        let xn = v(n * dm, 2.0);
        let (mut beta, mut alpha) = (vec![0.0f32; n * nv], vec![0.0f32; n * nv]);
        for i in 0..n * ba_items(&ly, nv) {
            beta_alpha(&ly, &xn, dm, nv, SyncPtr::new(&mut beta), SyncPtr::new(&mut alpha), i);
        }
        for (i, (b, al)) in beta.iter().zip(&alpha).enumerate() {
            let (t, h) = (i / nv, i % nv);
            // the same head as a layer of its own: one head an item on every CPU
            let row = |w: &[f32]| w[h * dm..(h + 1) * dm].to_vec();
            let one = RecLayer {
                l: 0,
                conv_taps: Vec::new(),
                dt_bias: vec![ly.dt_bias[h]],
                a: vec![ly.a[h]],
                beta_w: row(&ly.beta_w),
                alpha_w: row(&ly.alpha_w),
                norm_w: Vec::new(),
                hc: true,
                short: false,
                kda: false,
            };
            let (mut b1, mut a1) = ([0.0f32], [0.0f32]);
            let xt = &xn[t * dm..(t + 1) * dm];
            beta_alpha(&one, xt, dm, 1, SyncPtr::new(&mut b1), SyncPtr::new(&mut a1), 0);
            assert_eq!((b.to_bits(), al.to_bits()), (b1[0].to_bits(), a1[0].to_bits()), "token {t} head {h}");
        }
    }
}
