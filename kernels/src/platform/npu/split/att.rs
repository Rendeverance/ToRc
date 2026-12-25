//! att.rs - the back half of a qwen4exp (Qwen4) attention layer as one NPU graph (TORC_NPU_LAYER=att): attention over
//! the cache's cells with QSA's mask, the output gate, attn_output, the combine into the streams, the experts' mixer
//! and (TORC_NPU_LAYER=moe) the router and the shared expert, for a block of n rows. The ops follow llama.cpp's
//! qwen4exp builder (MIT, ggml-org: src/models/qwen4exp.cpp, build_layer_attn and build_hc_combine).
//!
//! The front half stays the CPU's: the first mixer, the q / k / v products (on the NPU as dense products), the norms
//! and rope, the cache rows and QSA's picks. So the cache and the picks are the CPU's, as decode and saving read them;
//! each call takes the cells it reads at f16 (from the CPU's 16-bit rows) and the mask (0 seen, -inf not) as inputs,
//! and nothing stays on the NPU between calls.
//!
//! Not bit-identical to the CPU path; checked against it by tolerance (KL).

use super::super::ggml::{self, T};
use super::Npu;
use super::rec::{MixSpec, RecPend};
use std::time::Instant;

/// An attention layer's back half: attn_output's id, the geometry, the experts' mixer and its dense parts.
#[derive(Clone, Copy)]
pub struct AttSpec {
    pub o: i32,
    pub hd: usize,
    pub nh: usize,
    pub nkv: usize,
    pub m1: MixSpec,
    pub dm: usize,
    pub hc: usize,
    pub eps: f32,
    /// the router's id and the shared expert's gate, up and down ids (-1 for none)
    pub router: i32,
    pub shared: [i32; 3],
}

/// One call's host buffers. In: res (n x hc x dm, the streams before the layer; replaced by the streams after its
/// mixer part), inj0 (n x hc, the first mixer's inject product before its 1 / hc), q (n x nh x hd, normed and
/// rotated), gate (n x nh hd), kf and vf (span x nkv x hd f16 bits, cells 0..span), mask (n x span f16 bits). Out:
/// mixed1 (n x dm), inj1 (n x hc), and logits (n x experts) and shared_y (n x dm) when the spec has them.
#[derive(Clone, Copy)]
pub struct AttIo {
    pub n: usize,
    pub span: usize,
    pub res: *mut f32,
    /// as rec.rs's HcSpec: another place in Npu::arena for the streams that come out (null: back into res)
    pub res_out: *mut f32,
    pub inj0: *const f32,
    pub q: *const f32,
    pub gate: *const f32,
    pub kf: *const u16,
    pub vf: *const u16,
    pub mask: *const u16,
    pub mixed1: *mut f32,
    pub inj1: *mut f32,
    pub logits: *mut f32,
    pub shared_y: *mut f32,
}

impl Npu {
    /// Starts the attention layer's back half for one block (see the module comment); rec_finish waits for it and
    /// writes its outputs. False, with nothing written, when the NPU cannot run it (the caller then runs the CPU path).
    ///
    /// # Safety
    /// Every pointer in io holds its sizes (AttIo); the outputs and res stay valid and untouched until rec_finish
    /// returns; the inputs and m1's norm table ([hc][dm]) are read before this returns (the table for as long as this
    /// Npu lives).
    pub unsafe fn att_begin(&mut self, s: &AttSpec, io: &AttIo) -> bool {
        // why a call is refused, said once a run (the caller then runs the CPU path)
        // the staged expert groups go with this graph or not at all
        let extra = std::mem::take(&mut self.extra);
        let nodes = 160 + 6 * extra.len();
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let no = |why: &str| {
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("npu: attention layer graph not run: {why}");
            }
            false
        };
        if self.busy || self.broken.is_some() || self.att_ok == Some(false) || self.g.x.is_none() || io.n == 0 {
            return no("the NPU is busy, broken or refused it before");
        }
        let x = self.g.x.as_ref().unwrap();
        let m = &s.m1;
        if x.hc_pre_gated.is_none() || x.hc_post.is_none() || m.inj < 0 {
            return no("no hyper-connection ops or inject");
        }
        if [s.o, m.down, m.up].iter().any(|&id| !self.whole(id))
            || !self.ok(m.inj)
            || (s.router >= 0 && !self.whole(s.router))
            || (s.shared[0] >= 0 && s.shared.iter().any(|&i| !self.whole(i)))
        {
            return no("a matrix is not on the NPU");
        }
        // SAFETY: the caller's table, by this function's contract
        let Some(n1) = (unsafe { self.konst(m.norm, [s.dm as i64, s.hc as i64, 1, 1]) }) else {
            return no("the mixer's norm table");
        };
        let (n, span) = (io.n, io.span);
        let (nn, sp, hd, nh, nkv) = (n as i64, span as i64, s.hd as i64, s.nh as i64, s.nkv as i64);
        let (dmi, hci) = (s.dm as i64, s.hc as i64);
        let tb = Instant::now();
        let f = &self.g.f;
        let xf = self.g.x.as_ref().unwrap();
        const F: usize = 4;
        let checked = self.att_ok;
        // SAFETY: tensors of this context over uploaded weights and tables; every view lies inside its source
        unsafe {
            let c = self.g.meta_ctx(nodes, true);
            if c.is_null() {
                return no("no graph context");
            }
            let gf = (f.ggml_new_graph_custom)(c, nodes, false);
            // the inputs to be copied: those the caller does not have in the arena
            let mut ins: Vec<(T, *const u8, usize)> = Vec::new();
            let mut input = |t: T, p: *const u8, bytes: usize| {
                (f.ggml_set_input)(t);
                if !self.put_at(t, p.cast(), bytes.div_ceil(4)) {
                    ins.push((t, p, bytes));
                }
                t
            };
            let (qb, kb) = (n * s.nh * s.hd * F, span * s.nkv * s.hd * 2);
            // rows of [a, b] a token: in the arena one row of a x b each, then in that shape (rec.rs)
            let rows4 = |input: &mut dyn FnMut(T, *const u8, usize) -> T, p: *const f32, a: i64, b: i64| {
                let len = n * (a * b) as usize;
                if self.in_arena(p, len) {
                    let t = input((f.ggml_new_tensor_2d)(c, ggml::F32, a * b, nn), p.cast(), len * F);
                    (xf.ggml_reshape_4d)(c, t, a, b, nn, 1)
                } else {
                    input((xf.ggml_new_tensor_4d)(c, ggml::F32, a, b, nn, 1), p.cast(), len * F)
                }
            };
            let res_in = rows4(&mut input, io.res, dmi, hci);
            let inj0 = input((f.ggml_new_tensor_2d)(c, ggml::F32, hci, nn), io.inj0 as *const u8, n * s.hc * F);
            let q = rows4(&mut input, io.q, hd, nh);
            let g = input((f.ggml_new_tensor_2d)(c, ggml::F32, hd * nh, nn), io.gate as *const u8, qb);
            let kc = input((f.ggml_new_tensor_2d)(c, ggml::F16, hd * nkv, sp), io.kf as *const u8, kb);
            let vc = input((f.ggml_new_tensor_2d)(c, ggml::F16, hd * nkv, sp), io.vf as *const u8, kb);
            let mask = input((f.ggml_new_tensor_2d)(c, ggml::F16, sp, nn), io.mask as *const u8, n * span * 2);
            // the cells as [hd, cells, nkv] and the queries as [hd, n, nh], as llama.cpp
            let cells = |t: T| {
                let v = (f.ggml_view_3d)(c, t, hd, nkv, sp, s.hd * 2, s.hd * s.nkv * 2, 0);
                (f.ggml_permute)(c, v, 0, 2, 1, 3)
            };
            let qp = (f.ggml_permute)(c, q, 0, 2, 1, 3);
            let fa = (f.ggml_flash_attn_ext)(c, qp, cells(kc), cells(vc), mask, 1.0 / (s.hd as f32).sqrt(), 0.0, 0.0);
            (f.ggml_prec_set_acc)(fa, ggml::PREC_F32);
            let att = (f.ggml_reshape_2d)(c, fa, hd * nh, nn);
            let gated = (f.ggml_mul)(c, att, (xf.ggml_sigmoid)(c, g));
            let yt = (f.ggml_mul_mat)(c, self.w[s.o as usize].t, gated); // [dm, n]
            // the combine (every stream adds the output times 2 sigmoid(inj / hc)), then the experts' mixer
            let inv = 1.0 / s.hc as f32;
            let wts = (f.ggml_scale)(c, (xf.ggml_sigmoid)(c, (f.ggml_scale)(c, inj0, inv)), 2.0);
            let r1 = (xf.hc_post.unwrap())(c, yt, res_in, wts, std::ptr::null_mut()); // [dm, hc, n]
            let xn = (f.ggml_mul)(c, (f.ggml_rms_norm)(c, r1, s.eps), n1);
            let flat = (xf.ggml_reshape_4d)(c, xn, dmi * hci, nn, 1, 1);
            // before the mixer's other products (rec.rs)
            let inj1 = (f.ggml_mul_mat)(c, self.w[m.inj as usize].t, flat); // [hc, n], before 1 / hc
            (f.ggml_build_forward_expand)(gf, inj1);
            let lo = (xf.ggml_silu)(c, (f.ggml_scale)(c, (f.ggml_mul_mat)(c, self.w[m.down as usize].t, flat), inv));
            let gate = (xf.ggml_reshape_4d)(c, (f.ggml_mul_mat)(c, self.w[m.up as usize].t, lo), dmi, hci, nn, 1);
            let mixed1 = (xf.hc_pre_gated.unwrap())(c, xn, gate, inv); // [dm, n]
            let wide = self.w[m.inj as usize].wide();
            let inj_out = super::rec::Narrow { t: inj1, dst: io.inj1, n, cols: s.hc, wide };
            let made = [r1, mixed1, inj1];
            let mut over = Vec::new();
            let len = n * s.dm * s.hc;
            if io.res_out.is_null() || !self.put_at(r1, io.res_out, len) {
                over.push((r1, if io.res_out.is_null() { io.res } else { io.res_out }, len));
            }
            if !self.put_at(mixed1, io.mixed1, n * s.dm) {
                over.push((mixed1, io.mixed1, n * s.dm));
            }
            let mut outs = Vec::new();
            if s.router >= 0 && !io.logits.is_null() {
                let w = &self.w[s.router as usize];
                outs.push(((f.ggml_mul_mat)(c, w.t, mixed1), io.logits, n * w.rows));
            }
            if s.shared[0] >= 0 && !io.shared_y.is_null() {
                let [gw, uw, dw] = s.shared.map(|i| self.w[i as usize].t);
                let act = (f.ggml_swiglu_split)(c, (f.ggml_mul_mat)(c, gw, mixed1), (f.ggml_mul_mat)(c, uw, mixed1));
                outs.push(((f.ggml_mul_mat)(c, dw, act), io.shared_y, n * s.dm));
            }
            let mut plain: Vec<(T, *mut f32, usize)> = Vec::new();
            for t in made {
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
                self.att_ok = Some(refused.is_none());
                if let Some(op) = refused {
                    eprintln!("npu: the backend does not take {op} of the attention layer graph; the CPU runs it");
                    (f.ggml_free)(c);
                    return false;
                }
            }
            // (7: an attention layer, which no other kind's shape starts with)
            let rows = |id: i32| if id >= 0 { self.w[id as usize].rows } else { 0 };
            let mut shape = vec![7, n, span, s.hd, s.nh, s.nkv, s.dm, s.hc, rows(m.down)];
            shape.extend([if io.logits.is_null() { 0 } else { rows(s.router) }]);
            shape.extend([if io.shared_y.is_null() { 0 } else { rows(s.shared[0]) }]);
            // what has a place in the arena is not in the plan
            shape.extend([ins.len(), over.len(), plain.len(), ffn_in.len()]);
            shape.extend(self.ffn_shape(&extra));
            match Self::place(&self.g, self.galloc, &mut self.planned, shape, gf) {
                Ok(true) => {}
                r => {
                    (f.ggml_free)(c);
                    if let Err(e) = r {
                        self.fail(e);
                    }
                    return no("the graph's memory");
                }
            }
            self.build_s += tb.elapsed().as_secs_f64();
            let tc = Instant::now();
            for &(t, src, len) in &ffn_in {
                ins.push((t, src as *const u8, len * F));
            }
            let free = f.ggml_free;
            if let Err(e) = self.put_all(&ins) {
                free(c);
                self.fail(e);
                return no("its inputs");
            }
            self.copy_in_s += tc.elapsed().as_secs_f64();
            if !self.queue(gf, super::Kind::Att) {
                // as begin: its memory may go once whatever was queued of it is done, waited for with the limit
                if self.drain() {
                    free(c);
                }
                return no("the compute call failed");
            }
            self.graphs += 1;
            self.busy = true;
            let (nt, nf): (T, *mut f32) = (std::ptr::null_mut(), std::ptr::null_mut());
            self.rec_pend = Some(RecPend {
                c,
                plain,
                over,
                inj: Some(inj_out),
                last: nt,
                new_s: nt,
                conv: nf,
                ssm: nf,
                taps: 0,
                channels: 0,
                wt: Vec::new(),
                sl: Vec::new(),
                check: None,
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
}
