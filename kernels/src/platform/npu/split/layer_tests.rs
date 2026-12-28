//! layer_tests.rs - the layer graphs (rec.rs with its mixes, att.rs and front.rs) on the fake NPU: what is left when
//! one throws, is never answered, gets no memory or cannot be queued. The numbers a layer makes are the chip's to
//! check.

use super::super::fake::{self, Act, Dsp, MADE};
use super::tests::some;
use super::*;

const N: usize = 3;
const DM: usize = 4;
const HC: usize = 2;
const LOW: usize = 3;
const FF: usize = 3;
const EXPERTS: usize = 5;
const TAPS: usize = 3;
/// (q|k|v is then 3 tiles wide, the fewest its check can go by)
const DS: usize = 16;
const NK: usize = 2;
const NV: usize = 2;
const CHANNELS: usize = (2 * NK + NV) * DS;
const HD: usize = 4;
const NH: usize = 2;
const NKV: usize = 1;
const SPAN: usize = 8;

/// The weights, (rows, cols) by id.
const WEIGHTS: [(usize, usize); 13] = [
    (CHANNELS, DM),
    (NV * DS, DM),
    (NV, DM),
    (NV, DM),
    (DM, NV * DS),
    (LOW, HC * DM),
    (HC * DM, LOW),
    (HC, HC * DM),
    (EXPERTS, DM),
    (FF, DM),
    (FF, DM),
    (DM, FF),
    (DM, NH * HD),
];
const ROUTER: i32 = 8;
const SHARED: [i32; 3] = [9, 10, 11];
const ATT_OUT: i32 = 12;

fn npu(d: &'static Dsp) -> Npu {
    let mut p = Npu::on(fake::open(d), Some(1)).unwrap();
    let w: Vec<Vec<f32>> = WEIGHTS.iter().enumerate().map(|(i, &(r, c))| some(r * c, i)).collect();
    for (i, (w, (rows, cols))) in w.iter().zip(WEIGHTS).enumerate() {
        // beta, alpha and the injects go up wide, as a model's do; the others, wide enough there, as they are
        p.wide = if matches!(i, 2 | 3 | 7) { WIDE } else { 1 };
        // SAFETY: w outlives the upload just below
        assert!(unsafe { p.weight(0, w.as_ptr().cast(), rows, cols) }.is_some());
    }
    assert!(p.upload().is_ok());
    p
}

/// What a layer reads and what it writes back.
#[derive(Clone, Debug, PartialEq)]
struct Rows {
    res: Vec<f32>,
    /// an attention layer's mix and inject go in here as well
    mixed: Vec<f32>,
    inj: Vec<f32>,
    logits: Vec<f32>,
    shared: Vec<f32>,
    conv: Vec<f32>,
    ssm: Vec<f32>,
}

/// One layer of either kind over its rows, with the tables that it uploads once.
struct Layer {
    att: bool,
    r: Rows,
    norms: [Vec<f32>; 2],
    /// the convolution's taps, dt, a and the gated norm
    tables: [Vec<f32>; 4],
    q: Vec<f32>,
    cells: Vec<u16>,
    /// the streams in and out, the mix, the logits and the shared expert's rows in the arena instead
    there: Option<[*mut f32; 5]>,
    /// the CPU's product that q|k|v is checked with
    cpu: Option<fn(&CpuMul, &[f32], &mut [f32])>,
}

impl Layer {
    fn new(att: bool) -> Layer {
        let r = Rows {
            res: some(N * HC * DM, 1),
            mixed: some(N * DM, 2),
            inj: some(N * HC, 3),
            logits: vec![9.0; N * EXPERTS],
            shared: vec![9.0; N * DM],
            conv: some((TAPS - 1) * CHANNELS, 4),
            ssm: some(NV * DS * DS, 5),
        };
        let tables = [CHANNELS * TAPS, NV, NV, DS].map(|n| some(n, n));
        // f16 bits: the keys, the values and the mask
        let cells = vec![0; SPAN * (NKV * HD).max(N)];
        Layer {
            att,
            r,
            norms: [some(HC * DM, 6), some(HC * DM, 7)],
            tables,
            q: some(N * NH * HD, 8),
            cells,
            there: None,
            cpu: None,
        }
    }

    fn begin(&mut self, p: &mut Npu) -> bool {
        self.begin_n(p, N)
    }

    /// The layer's first n rows.
    fn begin_n(&mut self, p: &mut Npu, n: usize) -> bool {
        let r = &mut self.r;
        let mix = |norm: &Vec<f32>| MixSpec { down: 5, up: 6, inj: 7, norm: norm.as_ptr() };
        let (m0, m1) = (mix(&self.norms[0]), mix(&self.norms[1]));
        let (res, mixed1, inj1) = (r.res.as_mut_ptr(), r.mixed.as_mut_ptr(), r.inj.as_mut_ptr());
        let (logits, shared_y) = (r.logits.as_mut_ptr(), r.shared.as_mut_ptr());
        let null = std::ptr::null_mut();
        let [res, res_out, mixed1, logits, shared_y] = self.there.unwrap_or([res, null, mixed1, logits, shared_y]);
        if self.att {
            let (nh, hd, nkv) = (NH, HD, NKV);
            let s = AttSpec { o: ATT_OUT, hd, nh, nkv, m1, dm: DM, hc: HC, eps: 1e-6, router: ROUTER, shared: SHARED };
            let (q, cells) = (self.q.as_ptr(), self.cells.as_ptr());
            let (gate, kf, vf, mask) = (q, cells, cells, cells);
            let inj0 = inj1;
            let io = AttIo { n, span: SPAN, res, res_out, inj0, q, gate, kf, vf, mask, mixed1, inj1, logits, shared_y };
            // SAFETY: every buffer holds its rows, and self outlives the finish in each test
            return unsafe { p.att_begin(&s, &io) };
        }
        let [conv_w, dt, a, norm] = [0, 1, 2, 3].map(|i| self.tables[i].as_ptr());
        let (taps, channels, ds, nk, nv) = (TAPS, CHANNELS, DS, NK, NV);
        let (qkv, gate, beta, alpha, out) = (0, 1, 2, 3, 4);
        let s = RecSpec {
            qkv,
            gate,
            beta,
            alpha,
            out,
            conv_w,
            dt,
            a,
            norm,
            taps,
            channels,
            ds,
            nk,
            nv,
            eps: 1e-6,
            cpu: self.cpu.map(|mul| CpuMul { ty: 0, w: std::ptr::null(), bytes: 0, rows: CHANNELS, cols: DM, mul }),
        };
        let (router, shared) = (ROUTER, SHARED);
        let h = HcSpec { m0, m1, dm: DM, hc: HC, res, res_out, mixed1, inj1, router, logits, shared, shared_y };
        let (conv, ssm) = (r.conv.as_mut_ptr(), r.ssm.as_mut_ptr());
        // SAFETY: as above
        unsafe { p.rec_begin(&s, null, DM, n, null, conv, ssm, Some(&h)) }
    }

    /// The contexts that stay when the layer is over: the weights' and its tables'.
    fn kept(&self) -> isize {
        if self.att { 2 } else { 7 }
    }
}

/// Each test's layer, of both kinds.
fn both(test: impl Fn(Layer)) {
    [false, true].into_iter().for_each(|att| test(Layer::new(att)));
}

#[test]
fn a_layers_outputs_land_and_its_context_is_freed() {
    both(|mut l| {
        let d = fake::dsp(&[]);
        let mut p = npu(d);
        let before = l.r.clone();
        assert!(l.begin(&mut p));
        assert_eq!(l.r, before, "nothing is written until the finish");
        // the NPU takes no other work meanwhile, and finish does not collect a layer's graph
        assert!(!l.begin(&mut p) && !p.finish());
        assert!(p.rec_finish() && !p.rec_finish());
        assert!(l.r.res.iter().chain(&l.r.mixed).all(|&v| v == MADE));
        let router = some(EXPERTS * DM, ROUTER as usize);
        let logit = |e: usize| router[e * DM..(e + 1) * DM].iter().map(|v| v * MADE).sum::<f32>();
        assert_eq!(l.r.logits, (0..N * EXPERTS).map(|i| logit(i % EXPERTS)).collect::<Vec<f32>>());
        assert!(l.r.inj != before.inj && l.r.shared != before.shared);
        if l.att {
            assert_eq!((&l.r.conv, &l.r.ssm), (&before.conv, &before.ssm));
        } else {
            assert!(l.r.conv.iter().all(|&v| v == MADE) && l.r.ssm.iter().all(|&v| v == MADE / 64.0));
        }
        assert_eq!((p.broken(), p.stats().1, fake::contexts()), (None, 1, l.kept()));
        drop(p);
        assert_eq!((d.count("close"), fake::contexts()), (1, 0));
    });
}

#[test]
fn a_layer_in_the_arena_is_read_and_written_there() {
    both(|mut l| {
        let d = fake::dsp(&[Act::Done, Act::Done, Act::Silent]);
        let at = fake::contexts();
        let mut p = npu(d);
        let mut o = Layer::new(l.att);
        // the largest of the rows, in whole alignments
        const ROOM: usize = 64;
        let base = p.arena(5 * ROOM * 4).unwrap();
        assert_eq!((base as usize % ARENA_ALIGN, p.arena(ROOM)), (0, Some(base)));
        // SAFETY (all below): five places of ROOM floats in the arena, which stays as long as p
        let there = [0, 1, 2, 3, 4].map(|i| unsafe { base.add(i * ROOM) });
        let read = |i: usize, n: usize| unsafe { std::slice::from_raw_parts(there[i], n) }.to_vec();
        for (at, from) in [(0, &l.r.res), (2, &l.r.mixed)] {
            unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), there[at], from.len()) };
        }
        l.there = Some(there);
        let before = l.r.clone();
        for _ in 0..2 {
            assert!(l.begin(&mut p) && p.rec_finish());
            // what the same layer gives through copies, and its streams are still there
            assert_eq!(read(0, N * HC * DM), before.res);
            assert_eq!((&l.r.res, &l.r.mixed, &l.r.logits), (&before.res, &before.mixed, &before.logits));
            assert!(read(1, N * HC * DM).iter().chain(&read(2, N * DM)).all(|&v| v == MADE));
        }
        assert_eq!((d.count("reserve"), d.count("place")), (1, 2));
        // with no answer the streams that went in are still whole, and the arena is not freed
        assert!(l.begin(&mut p) && !p.rec_finish() && p.lost);
        assert_eq!(read(0, N * HC * DM), before.res);
        assert!(p.arena(1 << 20).is_none());
        drop(p);
        assert_eq!((d.count("free buffer"), fake::contexts() - at), (0, l.kept() + 2));
        // the same numbers as a layer whose rows are copied
        let mut p = npu(fake::dsp(&[]));
        assert!(o.begin(&mut p) && p.rec_finish());
        assert_eq!((read(3, N * EXPERTS), read(4, N * DM)), (o.r.logits.clone(), o.r.shared.clone()));
    });
}

/// A CPU product that is off the fake's (MADE) by a little everywhere, as real ones are.
fn near(_: &CpuMul, _: &[f32], y: &mut [f32]) {
    y.iter_mut().enumerate().for_each(|(i, y)| *y = MADE + if i % 2 == 0 { 0.001 } else { -0.001 });
}

/// near, but a tenth off in the second tile.
fn a_tile_off(m: &CpuMul, x: &[f32], y: &mut [f32]) {
    near(m, x, y);
    y.chunks_exact_mut(CHANNELS).for_each(|r| r[32..64].iter_mut().for_each(|y| *y *= 1.1));
}

#[test]
fn a_layer_with_a_wrong_tile_is_run_again() {
    let d = fake::dsp(&[]);
    let mut p = npu(d);
    let mut l = Layer::new(false);
    let mut runs = 0;
    // (the fake gives the same again, which is then taken as it is)
    for (cpu, graphs) in [(near as fn(&CpuMul, &[f32], &mut [f32]), 1), (a_tile_off, 2), (near, 1)] {
        l.cpu = Some(cpu);
        assert!(l.begin(&mut p) && p.rec_finish());
        runs += graphs;
        assert_eq!(d.count("queue"), runs);
        assert!(l.r.conv.iter().chain(&l.r.res).all(|&v| v == MADE));
    }
    // in the arena too, where both runs read the streams that went in and write to the other place
    const ROOM: usize = 64;
    let base = p.arena(5 * ROOM * 4).unwrap();
    // SAFETY (both): five places of ROOM floats in the arena, which stays as long as p
    let there = [0, 1, 2, 3, 4].map(|i| unsafe { base.add(i * ROOM) });
    let place = |i: usize| unsafe { std::slice::from_raw_parts_mut(there[i], N * HC * DM) };
    let went_in = some(N * HC * DM, 10);
    place(0).copy_from_slice(&went_in);
    l.there = Some(there);
    l.cpu = Some(a_tile_off);
    assert!(l.begin(&mut p) && p.rec_finish());
    assert_eq!((d.count("queue"), &place(0)[..]), (runs + 2, &went_in[..]));
    assert!(place(1).iter().all(|&v| v == MADE));
    l.there = None;
    // a second run with no answer: nothing of the first is written
    let d = fake::dsp(&[Act::Done, Act::Silent]);
    let mut p = npu(d);
    let before = l.r.clone();
    l.cpu = Some(a_tile_off);
    assert!(l.begin(&mut p) && !p.rec_finish() && p.broken().is_some());
    assert_eq!(l.r, before);
}

#[test]
fn a_tile_stands_out_by_its_neighbours() {
    let want: Vec<f32> = (0..256).map(|i| (i as f32 * 0.7).sin()).collect();
    let noisy = |k: f32| want.iter().enumerate().map(|(i, v)| v + k * (i as f32 * 1.3).cos()).collect::<Vec<f32>>();
    for k in [0.001, 0.02] {
        let mut got = noisy(k);
        assert!(super::rec::off_by(&got, &want) < super::rec::OFF);
        got[96..128].iter_mut().for_each(|v| *v += 8.0 * k);
        assert!(super::rec::off_by(&got, &want) > super::rec::OFF);
    }
    assert_eq!(super::rec::off_by(&want, &want), 0.0);
    let mut got = noisy(0.001);
    got[5] = f32::NAN;
    assert!(super::rec::off_by(&got, &want) > super::rec::OFF);
}

/// What must hold once the NPU is given up for a fault in layer `l`.
fn over(p: &mut Npu, l: &mut Layer, before: &Rows) {
    assert_eq!(l.r, *before, "nothing is written for a graph that failed");
    assert!(p.broken().is_some() && !p.busy && p.rec_pend.is_none());
    // no layer of either kind is started again, and nothing is left to collect
    assert!(!l.begin(p) && !Layer::new(!l.att).begin(p) && !p.rec_finish() && !p.finish());
    assert_eq!(l.r, *before);
}

#[cfg(npu_guard)]
#[test]
fn a_layer_graph_that_throws_leaves_the_layer_to_the_cpu() {
    both(|mut l| {
        let d = fake::dsp(&[Act::Done, Act::Throw]);
        let mut p = npu(d);
        assert!(l.begin(&mut p) && p.rec_finish());
        let before = l.r.clone();
        assert!(l.begin(&mut p) && !p.rec_finish());
        over(&mut p, &mut l, &before);
        assert_eq!((d.count("queue"), fake::contexts()), (2, l.kept()));
        // its thread is back, so the session is closed as after any other work
        drop(p);
        assert_eq!((d.count("close"), fake::contexts()), (1, 0));
    });
}

#[test]
fn a_layer_graph_without_an_answer_is_left_alone() {
    for act in [Act::Silent, Act::Abort] {
        both(|mut l| {
            let d = fake::dsp(&[Act::Done, act]);
            let at = fake::contexts();
            let mut p = npu(d);
            assert!(l.begin(&mut p) && p.rec_finish());
            let before = l.r.clone();
            assert!(l.begin(&mut p) && !p.rec_finish());
            over(&mut p, &mut l, &before);
            // the graph's context stays, and so does everything the thread inside ggml may use
            assert_eq!(fake::contexts() - at, l.kept() + 1);
            drop(p);
            assert_eq!((d.count("free buffer"), d.count("close")), (0, 0));
            assert_eq!(fake::contexts() - at, l.kept() + 1);
        });
    }
}

#[test]
fn a_layer_graph_that_cannot_be_queued_is_drained_with_a_limit() {
    both(|mut l| {
        let d = fake::dsp(&[Act::Done, Act::Done, Act::Silent]);
        let at = fake::contexts();
        let mut p = npu(d);
        let before = l.r.clone();
        *d.refuse.lock().unwrap() = 1;
        assert!(!l.begin(&mut p));
        // what was queued is waited for and freed, and the NPU is still good
        assert_eq!((d.count("queue"), d.count("wait"), p.broken()), (1, 1, None));
        assert_eq!((fake::contexts() - at, &l.r), (l.kept(), &before));
        *d.refuse.lock().unwrap() = 0;
        assert!(l.begin(&mut p) && p.rec_finish());
        // with no answer to that wait either, the engine has its thread back and the memory is left alone
        let before = l.r.clone();
        *d.refuse.lock().unwrap() = 1;
        assert!(!l.begin(&mut p));
        over(&mut p, &mut l, &before);
        drop(p);
        assert_eq!((d.count("close"), fake::contexts() - at), (0, l.kept() + 1));
    });
}

#[test]
fn a_layer_graph_refused_memory_leaves_no_plan_behind() {
    both(|mut l| {
        let d = fake::dsp(&[]);
        let mut p = npu(d);
        let before = l.r.clone();
        *d.full.lock().unwrap() = true;
        assert!(!l.begin(&mut p) && !l.begin(&mut p));
        // planned anew each time, and never placed by the plan that failed
        assert_eq!((d.count("reserve"), d.count("place"), d.count("queue"), p.broken()), (2, 0, 0, None));
        assert_eq!((&l.r, fake::contexts()), (&before, l.kept()));
        *d.full.lock().unwrap() = false;
        assert!(l.begin(&mut p) && p.rec_finish());
        assert!(l.begin(&mut p) && p.rec_finish());
        assert_eq!((d.count("reserve"), d.count("place")), (3, 2));
        // fewer rows, and the other kind, are shapes of their own
        assert!(l.begin_n(&mut p, N - 1) && p.rec_finish());
        let mut o = Layer::new(!l.att);
        assert!(o.begin(&mut p) && p.rec_finish() && l.begin(&mut p) && p.rec_finish());
        assert_eq!((d.count("reserve"), d.count("place")), (6, 5));
        drop(p);
        assert_eq!(fake::contexts(), 0);
    });
}

#[cfg(npu_guard)]
#[test]
fn an_exception_on_the_way_to_or_from_a_layer_graph_is_caught() {
    for what in ["buffer", "set", "reserve", "queue", "get"] {
        both(|mut l| {
            let d = fake::dsp(&[]);
            let mut p = npu(d);
            let mut before = l.r.clone();
            fake::throws(what);
            assert!(!(l.begin(&mut p) && p.rec_finish()), "{what}");
            // (the logits and the shared expert's rows are made again by the CPU: they may hold anything)
            (before.logits, before.shared) = (l.r.logits.clone(), l.r.shared.clone());
            if !l.att {
                // so are a DeltaNet layer's mix and inject
                (before.mixed, before.inj) = (l.r.mixed.clone(), l.r.inj.clone());
            }
            over(&mut p, &mut l, &before);
            drop(p);
            assert_eq!((d.count("close"), fake::contexts()), (1, 0), "{what}");
        });
    }
}

/// An attention layer's front over the streams at `res`.
struct Front {
    norm: Vec<f32>,
    inj: Vec<f32>,
    y: [Vec<f32>; 5],
    /// the CPU's product that q is checked with
    cpu: Option<fn(&CpuMul, &[f32], &mut [f32])>,
}

impl Front {
    /// The matrices of its products: the third is narrow, so it is on the NPU wide.
    const W: [i32; 5] = [0, 1, 2, SHARED[0], ROUTER];

    fn new() -> Front {
        let y = Front::W.map(|w| vec![9.0; N * WEIGHTS[w as usize].0]);
        Front { norm: some(HC * DM, 6), inj: some(N * HC, 12), y, cpu: None }
    }

    /// `there`: where the first product goes instead; without `last` the last one is not wanted.
    fn begin(&mut self, p: &mut Npu, res: *const f32, there: Option<*mut f32>, last: bool) -> bool {
        let m0 = MixSpec { down: 5, up: 6, inj: 7, norm: self.norm.as_ptr() };
        let mut w = Front::W;
        if !last {
            w[4] = -1;
        }
        let cpu = self.cpu.map(|mul| CpuMul { ty: 0, w: std::ptr::null(), bytes: 0, rows: CHANNELS, cols: DM, mul });
        let s = FrontSpec { m0, w, dm: DM, hc: HC, eps: 1e-6, cpu };
        let mut y = self.y.each_mut().map(|y| y.as_mut_ptr());
        y[0] = there.unwrap_or(y[0]);
        // SAFETY: every buffer holds its rows and outlives the finish
        unsafe { p.front_begin(&s, &FrontIo { n: N, res, inj0: self.inj.as_mut_ptr(), y }) }
    }
}

#[test]
fn a_front_gives_its_products_and_leaves_the_streams() {
    let d = fake::dsp(&[]);
    let mut p = npu(d);
    let (mut f, res) = (Front::new(), some(N * HC * DM, 10));
    let inj = f.inj.clone();
    assert!(f.begin(&mut p, res.as_ptr(), None, false) && f.inj == inj);
    // (its end is heard of some time after it was started)
    while !p.ready() {
        std::thread::yield_now();
    }
    assert!(p.rec_finish() && f.inj != inj);
    assert_eq!(f.y[4], vec![9.0; N * EXPERTS], "not wanted");
    // each product's own rows: the mixer's output is MADE throughout
    let product = |w: usize| {
        let rows: Vec<f32> =
            some(WEIGHTS[w].0 * DM, w).chunks_exact(DM).map(|r| r.iter().map(|v| v * MADE).sum()).collect();
        rows.repeat(N)
    };
    let all = |f: &Front, n: usize| (0..n).all(|i| f.y[i] == product(Front::W[i] as usize));
    assert!(all(&f, 4));
    // in the arena the streams are read, and a product is written, where they are
    let base = p.arena((N * HC * DM + 32 + N * CHANNELS) * 4).unwrap();
    // SAFETY: two places in the arena, which stays as long as p
    let big = unsafe {
        std::ptr::copy_nonoverlapping(res.as_ptr(), base, res.len());
        base.add(res.len().next_multiple_of(32))
    };
    let (first, sets) = (f.y[0].clone(), d.count("set"));
    f.y[0].fill(9.0);
    assert!(f.begin(&mut p, base, Some(big), true) && p.rec_finish());
    assert_eq!((d.count("set"), &f.y[0]), (sets, &vec![9.0; first.len()]));
    // SAFETY: as above
    assert_eq!(unsafe { std::slice::from_raw_parts(big, first.len()) }, first);
    f.y[0] = first;
    assert!(all(&f, 5) && p.broken().is_none());
    // a q that the CPU's rows do not fit is made again, with the same outputs
    let runs = d.count("queue");
    f.cpu = Some(a_tile_off);
    assert!(f.begin(&mut p, base, None, true) && p.rec_finish() && all(&f, 5));
    assert_eq!(d.count("queue"), runs + 2);
    drop(p);
    assert_eq!((d.count("close"), fake::contexts()), (1, 0));
}

#[test]
fn a_front_that_fails_leaves_the_streams_and_the_inject() {
    let faults = vec![("silent", Act::Silent), ("abort", Act::Abort), ("refused", Act::Done), ("full", Act::Done)];
    #[cfg(npu_guard)]
    let faults = {
        let throws = ["wait", "set", "reserve", "queue", "get"];
        [faults, throws.map(|w| (w, if w == "wait" { Act::Throw } else { Act::Done })).to_vec()].concat()
    };
    for (what, act) in faults {
        let d = fake::dsp(&[act]);
        let mut p = npu(d);
        let (mut f, res) = (Front::new(), some(N * HC * DM, 10));
        // (its table is there, so that what throws is the graph's)
        // SAFETY: the table lives as long as p
        assert!(unsafe { p.konst(f.norm.as_ptr(), [DM as i64, HC as i64, 1, 1]) }.is_some());
        let inj = f.inj.clone();
        *d.refuse.lock().unwrap() = (what == "refused") as i32;
        *d.full.lock().unwrap() = what == "full";
        #[cfg(npu_guard)]
        if matches!(what, "set" | "reserve" | "queue" | "get") {
            fake::throws(what);
        }
        assert!(!(f.begin(&mut p, res.as_ptr(), None, true) && p.rec_finish()), "{what}");
        assert!(f.inj == inj && !p.busy && p.rec_pend.is_none(), "{what}");
        // a refusal is not a fault of the NPU's
        assert_eq!(p.broken().is_none(), matches!(what, "refused" | "full"), "{what}");
    }
}

#[test]
fn staged_groups_go_with_one_begin_or_none() {
    both(|mut l| {
        let d = fake::dsp(&[]);
        let mut p = npu(d);
        let (x, mut y) = (some(N * DM, 9), vec![9.0; N * DM]);
        let ffn_y = y.as_mut_ptr();
        let g = [NpuGroup { x: x.as_ptr(), cols: DM, n: N, mm: std::ptr::null(), n_mm: 0, ffn: SHARED, ffn_y }];
        // SAFETY: x and y outlive every finish here
        let stage = |p: &mut Npu| assert!(unsafe { p.stage_ffns(&g) });
        // SAFETY: y's rows, with no graph in flight
        let made = || unsafe { std::slice::from_raw_parts(ffn_y, N * DM) }.iter().filter(|&&v| v != 9.0).count();
        // a begin that is refused drops them
        stage(&mut p);
        *d.full.lock().unwrap() = true;
        assert!(!l.begin(&mut p));
        *d.full.lock().unwrap() = false;
        assert!(l.begin(&mut p) && p.rec_finish());
        // so does unstage, for a caller whose begin never came this far
        stage(&mut p);
        p.unstage();
        assert!(l.begin(&mut p) && p.rec_finish());
        assert_eq!(made(), 0);
        stage(&mut p);
        assert!(l.begin(&mut p) && p.rec_finish());
        assert_eq!(made(), N * DM);
        drop(p);
    });
}
