//! front.rs - the front of a qwen4exp (Qwen4) attention layer as one NPU graph: the layer's first mixer and the
//! products of its output, q (with the output gate), k and v and the indexer's key and query, for a block of n rows.
//! The CPU has the rest of the front, since the cache is its: norms, rope, the cache's rows and the indexer's picks.
//! Then the back half goes to the NPU (att.rs).
//!
//! Run while the CPU has the other half's experts, this takes the time in which neither waits for the other: the
//! caller asks [`Npu::ready`] between two parts of its own work, and [`Npu::rec_finish`] writes the outputs.
//!
//! Not bit-identical to the CPU path; checked against it by tolerance (KL).

use super::super::ggml::{self, T};
use super::rec::{Check, CpuMul, MixSpec, Narrow, RecPend};
use super::{Kind, Npu};
use std::sync::atomic::Ordering;
use std::time::Instant;

/// The first mixer, and the matrices by id: q, k, v and the indexer's key and query (-1 for one that is not wanted).
#[derive(Clone, Copy)]
pub struct FrontSpec {
    pub m0: MixSpec,
    pub w: [i32; 5],
    pub dm: usize,
    pub hc: usize,
    pub eps: f32,
    /// q's product on the CPU, to check the block's last rows against (Npu::right); None checks nothing
    pub cpu: Option<CpuMul>,
}

/// The rows a front's q is checked by.
const LAST: usize = 3;

/// One call's buffers. In: res (n x hc x dm), only read. Out: inj0 (n x hc, the mixer's inject product before its
/// 1 / hc) and y, each product's rows (n x the matrix's rows). res and y may lie in Npu::arena.
#[derive(Clone, Copy)]
pub struct FrontIo {
    pub n: usize,
    pub res: *const f32,
    pub inj0: *mut f32,
    pub y: [*mut f32; 5],
}

impl Npu {
    /// Whether the graph that front_begin started has come to its end: rec_finish then waits for nothing. A graph that
    /// fails may never say so; rec_finish finds that out.
    pub fn ready(&self) -> bool {
        self.ended.load(Ordering::Acquire)
    }

    /// Starts the front for one half block (see the module comment); rec_finish waits for it and writes its outputs.
    /// False, with nothing written, when the NPU cannot run it (the caller then runs the CPU path).
    ///
    /// # Safety
    /// Every pointer in io holds its rows (FrontIo; y's only where w has a matrix). The outputs and res stay valid and
    /// untouched until rec_finish returns, and m0's norm table lives as long as this Npu.
    pub unsafe fn front_begin(&mut self, s: &FrontSpec, io: &FrontIo) -> bool {
        let (n, m) = (io.n, &s.m0);
        if self.busy || self.broken.is_some() || self.front_ok == Some(false) || n == 0 {
            return false;
        }
        if self.g.x.as_ref().is_none_or(|x| x.hc_pre_gated.is_none())
            || [m.down, m.up].iter().any(|&id| !self.whole(id))
            || !self.ok(m.inj)
            || s.w.iter().any(|&id| id >= 0 && !self.ok(id))
        {
            return false;
        }
        // SAFETY: the caller's table, by this function's contract
        let Some(n0) = (unsafe { self.konst(m.norm, [s.dm as i64, s.hc as i64, 1, 1]) }) else { return false };
        let (nn, dmi, hci, len) = (n as i64, s.dm as i64, s.hc as i64, n * s.dm * s.hc);
        const NODES: usize = 48;
        let tb = Instant::now();
        let f = &self.g.f;
        let xf = self.g.x.as_ref().unwrap();
        // SAFETY: tensors of this context over uploaded weights and tables
        unsafe {
            let c = self.g.meta_ctx(NODES, true);
            if c.is_null() {
                return false;
            }
            let gf = (f.ggml_new_graph_custom)(c, NODES, false);
            let out = |t: T| {
                (f.ggml_set_output)(t);
                (f.ggml_build_forward_expand)(gf, t);
            };
            // (one row a token, then in the streams' shape: rec.rs)
            let leaf = (f.ggml_new_tensor_2d)(c, ggml::F32, dmi * hci, nn);
            (f.ggml_set_input)(leaf);
            let there = self.put_at(leaf, io.res, len);
            let r = (xf.ggml_reshape_4d)(c, leaf, dmi, hci, nn, 1);
            // the mixer, as rec.rs has it
            let inv = 1.0 / s.hc as f32;
            let xn = (f.ggml_mul)(c, (f.ggml_rms_norm)(c, r, s.eps), n0);
            let flat = (xf.ggml_reshape_4d)(c, xn, dmi * hci, nn, 1, 1);
            // before the mixer's other products (rec.rs)
            let inj = (f.ggml_mul_mat)(c, self.w[m.inj as usize].t, flat); // [hc, n], before 1 / hc
            out(inj);
            let mut narrow = vec![Narrow { t: inj, dst: io.inj0, n, cols: s.hc, wide: self.w[m.inj as usize].wide() }];
            let lo = (xf.ggml_silu)(c, (f.ggml_scale)(c, (f.ggml_mul_mat)(c, self.w[m.down as usize].t, flat), inv));
            let gate = (xf.ggml_reshape_4d)(c, (f.ggml_mul_mat)(c, self.w[m.up as usize].t, lo), dmi, hci, nn, 1);
            let mixed = (xf.hc_pre_gated.unwrap())(c, xn, gate, inv); // [dm, n]
            let mut plain: Vec<(T, *mut f32, usize)> = Vec::new();
            let mut ys = Vec::new();
            // (8: a front, which no other kind's shape starts with)
            let mut shape = vec![8, n, s.dm, s.hc, self.w[m.down as usize].rows, there as usize];
            for (&id, &y) in s.w.iter().zip(&io.y) {
                if id < 0 {
                    shape.push(0);
                    continue;
                }
                let w = &self.w[id as usize];
                let t = (f.ggml_mul_mat)(c, w.t, mixed);
                out(t);
                let placed = w.times == 1 && self.put_at(t, y, n * w.rows);
                if w.times > 1 {
                    narrow.push(Narrow { t, dst: y, n, cols: w.rows, wide: w.wide() });
                } else if !placed {
                    plain.push((t, y, n * w.rows));
                }
                // what has a place in the arena is not in the plan
                shape.push(2 * w.wide() + placed as usize);
                ys.push(t);
            }
            // q's last rows and its input's, for the check
            let last = |t: T, cols: usize| {
                let (row, all) = (cols * 4, LAST * cols * 4);
                let v = (xf.ggml_view_4d)(c, t, cols as i64, LAST as i64, 1, 1, row, all, all, (n - LAST) * row);
                let v = (f.ggml_cont)(c, v);
                out(v);
                v
            };
            let fits = |m: &CpuMul| s.w[0] >= 0 && self.w[s.w[0] as usize].wide() == m.rows && m.cols == s.dm;
            let cpu = s.cpu.filter(|m| n >= LAST && fits(m));
            let rows = cpu.map(|m| (m, last(mixed, s.dm), last(ys[0], m.rows)));
            shape.push(rows.is_some() as usize);
            if self.front_ok.is_none() {
                // asked once, node by node: a backend that refuses one op leaves the fronts to the CPU for good
                let refused = (0..(f.ggml_graph_n_nodes)(gf))
                    .any(|i| !(f.ggml_backend_supports_op)(self.g.be, (xf.ggml_graph_node)(gf, i)));
                self.front_ok = Some(!refused);
                if refused {
                    eprintln!("npu: the backend does not take the attention layers' fronts; the CPU runs them");
                    (f.ggml_free)(c);
                    return false;
                }
            }
            match Self::place(&self.g, self.galloc, &mut self.planned, shape, gf) {
                Ok(true) => {}
                r => {
                    (f.ggml_free)(c);
                    if let Err(e) = r {
                        self.fail(e);
                    }
                    return false;
                }
            }
            self.build_s += tb.elapsed().as_secs_f64();
            let tc = Instant::now();
            let free = f.ggml_free;
            let ins = if there { Vec::new() } else { vec![(leaf, io.res.cast(), len * 4)] };
            if let Err(e) = self.put_all(&ins) {
                free(c);
                self.fail(e);
                return false;
            }
            self.copy_in_s += tc.elapsed().as_secs_f64();
            self.ended.store(false, Ordering::Release);
            if !self.queue(gf, Kind::Front) {
                // as begin: its memory may go once whatever was queued of it is done, waited for with the limit
                if self.drain() {
                    free(c);
                }
                return false;
            }
            self.graphs += 1;
            self.busy = true;
            let mut p = RecPend::of(c, plain, Vec::new(), narrow);
            p.check = rows.map(|(cpu, x, y)| Check { gf, kind: Kind::Front, ins, n: LAST, x, y, turned: false, cpu });
            self.rec_pend = Some(p);
        }
        if self.waiter.start() {
            return true;
        }
        // as rec_begin: no helper to wait with, so the NPU is given up with the graph and its buffers left as they are
        self.rec_pend = None;
        self.give_up("the thread that waits for it has ended".into());
        false
    }
}
