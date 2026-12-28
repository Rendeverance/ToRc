//! torc-recipe <model.torc> [options]: what a set of weight types costs and gains, in one load. Meant for TORC_RECIPE
//! (recipe.rs), but it measures any model file.
//!
//!   pass=<tokens.int32>,<P>,<R>       reads P tokens, then writes the text that follows them: R rounds of one decode
//!                                     and one verify pass each of 1, 2, 3 and 4 tokens (the order turns every round).
//!                                     Prints the median and mean milliseconds of each, and a hash of all the logits.
//!   text=<name>,<tokens.int32>,<N>,<FROM>[,<ref.f32>]
//!                                     reads the first N tokens and scores positions FROM..N-1: the perplexity, and
//!                                     KL(ref || this) against the reference's logits (every position's from 0, f32),
//!                                     over the tokens within 16 nats of the reference's top one. Repeatable.
//!   base=<dir>                        also KL(base || this) and the agreement of the top token against
//!                                     <dir>/<name>.f32, for texts without a reference; save=1 writes it
//!   out=<prefix>                      each position's numbers into <prefix>.<name>.txt: position, nll, KL(ref),
//!                                     KL(base), the top token, and the reference's and the base's
//!   block=512 ctx=4608

use rayon::prelude::*;
use std::io::{Read, Seek, SeekFrom, Write};
use std::time::Instant;

type Res<T> = std::result::Result<T, String>;

fn tokens(path: &str) -> Res<Vec<u32>> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: f32 has no padding and u8 no alignment, and every bit pattern is an f32
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// Rows of `nv` floats from a file.
fn rows(path: &str, row: usize, n: usize, nv: usize, out: &mut Vec<f32>) -> Res<()> {
    out.resize(n * nv, 0.0);
    let mut f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    f.seek(SeekFrom::Start((row * nv * 4) as u64)).map_err(|e| format!("{path}: {e}"))?;
    f.read_exact(bytes_mut(out)).map_err(|e| format!("{path}, rows {row}+{n}: {e}"))
}

fn top(l: &[f32]) -> usize {
    model::ops::argmax(l)
}

/// ln of the sum of exp(l), about its largest.
fn lse(l: &[f32]) -> f64 {
    let mx = l.iter().fold(f32::MIN, |a, &v| a.max(v)) as f64;
    l.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln() + mx
}

/// KL(r || l) over r's tokens within 16 nats of its top.
fn kl(r: &[f32], l: &[f32], zl: f64) -> f64 {
    let zr = lse(r);
    let mx = r.iter().fold(f32::MIN, |a, &v| a.max(v)) as f64;
    r.iter()
        .zip(l)
        .filter(|&(&a, _)| a as f64 > mx - 16.0)
        .map(|(&a, &b)| {
            let lp = a as f64 - zr;
            lp.exp() * (lp - (b as f64 - zl))
        })
        .sum()
}

fn pct(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[((s.len() - 1) as f64 * q).round() as usize]
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn time_passes(m: &mut model::Model, spec: &str, nv: usize, block: usize) -> Res<()> {
    let f: Vec<&str> = spec.split(',').collect();
    let [path, p, r] = f[..] else { return Err("pass=<tokens>,<P>,<R>".into()) };
    let (p0, rounds): (usize, usize) = (p.parse().map_err(|_| "P")?, r.parse().map_err(|_| "R")?);
    let t = tokens(path)?;
    // the first rounds warm up and are not counted
    let warm = 4;
    let need = p0 + (rounds + warm) * 11;
    if t.len() < need {
        return Err(format!("{path}: {} tokens, {need} wanted", t.len()));
    }
    m.clear_states();
    let t0 = Instant::now();
    m.prefill_blocks(&t[..p0], block, false, &mut |_, _| {}).map_err(|e| e.0)?;
    eprintln!("pass: {p0} tokens read in {:.2} s", t0.elapsed().as_secs_f64());
    let mut lg = vec![0f32; 4 * nv];
    let mut ms: [Vec<f64>; 5] = Default::default();
    let (mut at, mut h) = (p0, 0xcbf29ce484222325u64);
    for r in 0..rounds + warm {
        for k in 0..5 {
            // kind 0: decode; kinds 1 to 4: a verify pass of that many tokens, all kept
            let kind = (k + r) % 5;
            let n = kind.max(1);
            let s = Instant::now();
            if kind == 0 {
                m.decode(t[at], at as u32, &mut lg[..nv]).map_err(|e| e.0)?;
            } else {
                m.verify(&t[at..at + n], at as u32, &mut lg[..n * nv]).map_err(|e| e.0)?;
                m.commit(n);
            }
            let d = s.elapsed().as_secs_f64() * 1e3;
            if r >= warm {
                ms[kind].push(d);
            }
            for v in &lg[..n * nv] {
                h = (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
            }
            at += n;
        }
    }
    let line = |f: &dyn Fn(&[f64]) -> f64| ms.iter().map(|v| format!("{:.2}", f(v))).collect::<Vec<_>>().join(" ");
    println!("PASS median ms: decode, 1 2 3 4 tokens: {}", line(&|v| pct(v, 0.5)));
    println!("PASS mean ms: decode, 1 2 3 4 tokens: {}", line(&mean));
    println!("PASS 20% ms: decode, 1 2 3 4 tokens: {}", line(&|v| pct(v, 0.2)));
    println!("PASS logits hash {h:016x}");
    Ok(())
}

struct Score {
    pos: usize,
    nll: f64,
    kr: f64,
    kb: f64,
    top: usize,
    tr: usize,
    tb: usize,
}

fn score(m: &mut model::Model, spec: &str, nv: usize, block: usize, opt: &dyn Fn(&str) -> Option<String>) -> Res<()> {
    let f: Vec<&str> = spec.split(',').collect();
    if !(4..=5).contains(&f.len()) {
        return Err("text=<name>,<tokens>,<N>,<FROM>[,<ref>]".into());
    }
    let (name, path) = (f[0], f[1]);
    let (n, from): (usize, usize) = (f[2].parse().map_err(|_| "N")?, f[3].parse().map_err(|_| "FROM")?);
    let t = tokens(path)?;
    if t.len() < n || from + 1 >= n {
        return Err(format!("{path}: {} tokens, {n} wanted", t.len()));
    }
    // (a text with a reference needs no base)
    let base = opt("base=").filter(|_| f.len() < 5).map(|d| format!("{d}/{name}.f32"));
    let save = opt("save=").as_deref() == Some("1");
    let mut w = match &base {
        Some(b) if save => {
            Some(std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(b).map_err(|e| format!("{b}: {e}"))?))
        }
        _ => None,
    };
    m.clear_states();
    let mut lg = vec![0f32; block.min(n) * nv];
    let (mut rf, mut bf) = (Vec::new(), Vec::new());
    let mut all: Vec<Score> = Vec::new();
    let t0 = Instant::now();
    let mut read = 0.0;
    for a in (0..n).step_by(block) {
        let k = block.min(n - a);
        let s = Instant::now();
        if a + k <= from {
            m.prefill(&t[a..a + k], a as u32, &mut []).map_err(|e| e.0)?;
            read += s.elapsed().as_secs_f64();
            continue;
        }
        m.prefill(&t[a..a + k], a as u32, &mut lg[..k * nv]).map_err(|e| e.0)?;
        read += s.elapsed().as_secs_f64();
        // the rows scored: FROM.. to the one before the last token, which nothing follows
        let (r0, r1) = (a.max(from), (a + k).min(n - 1));
        let here = &lg[(r0 - a) * nv..(r1 - a) * nv];
        if let Some(p) = f.get(4) {
            rows(p, r0, r1 - r0, nv, &mut rf)?;
        }
        if let Some(w) = w.as_mut() {
            for row in here.chunks_exact(nv) {
                let b: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                w.write_all(&b).map_err(|e| e.to_string())?;
            }
        } else if let Some(b) = &base {
            rows(b, r0 - from, r1 - r0, nv, &mut bf)?;
        }
        let (rf, bf, t) = (&rf, &bf, &t);
        all.par_extend(here.par_chunks_exact(nv).enumerate().map(|(i, l)| {
            let z = lse(l);
            let against = |v: &[f32]| match v.get(i * nv..(i + 1) * nv) {
                Some(r) => (kl(r, l, z), top(r)),
                None => (f64::NAN, usize::MAX),
            };
            let ((kr, tr), (kb, tb)) = (against(rf), against(bf));
            Score { pos: r0 + i, nll: z - l[t[r0 + i + 1] as usize] as f64, kr, kb, top: top(l), tr, tb }
        }));
    }
    let c = all.len();
    let of = |g: fn(&Score) -> f64| all.iter().map(g).collect::<Vec<f64>>();
    let mut say = format!(
        "TEXT {name}: {c} positions, read {:.0} tok/s, mean nll {:.5}, perplexity {:.4}",
        n as f64 / read,
        mean(&of(|s| s.nll)),
        mean(&of(|s| s.nll)).exp()
    );
    let same = |g: fn(&Score) -> bool| 100.0 * all.iter().filter(|s| g(s)).count() as f64 / c as f64;
    if f.len() == 5 {
        let k = of(|s| s.kr);
        say += &format!(
            ", KL(ref) {:.5} median {:.5} 99% {:.3}, top {:.2}%",
            mean(&k),
            pct(&k, 0.5),
            pct(&k, 0.99),
            same(|s| s.top == s.tr)
        );
    }
    if base.is_some() && !save {
        let k = of(|s| s.kb);
        say += &format!(
            ", KL(base) {:.5} median {:.5} 99% {:.3}, top {:.2}%",
            mean(&k),
            pct(&k, 0.5),
            pct(&k, 0.99),
            same(|s| s.top == s.tb)
        );
    }
    println!("{say} ({:.0} s)", t0.elapsed().as_secs_f64());
    if let Some(p) = opt("out=") {
        let p = format!("{p}.{name}.txt");
        let lines: String = all
            .iter()
            .map(|s| {
                let id = |v: usize| if v == usize::MAX { -1 } else { v as i64 };
                format!("{} {:.6} {:.6} {:.6} {} {} {}\n", s.pos, s.nll, s.kr, s.kb, s.top, id(s.tr), id(s.tb))
            })
            .collect();
        std::fs::write(&p, lines).map_err(|e| format!("{p}: {e}"))?;
    }
    Ok(())
}

fn run(args: &[String]) -> Res<()> {
    let Some(path) = args.first() else { return Err("usage: torc-recipe <model.torc> [options]".into()) };
    let opt = |k: &str| args.iter().find_map(|a| a.strip_prefix(k)).map(str::to_string);
    let num = |k: &str, d: usize| opt(k).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (block, ctx) = (num("block=", 512), num("ctx=", 4608));
    eprintln!("torc-recipe: switches {}", model::switches::listed());
    let threads = model::pool::init(0).threads;
    let t0 = Instant::now();
    let mut m = model::Model::load(path, ctx as u32).map_err(|e| e.0)?;
    let laid = m.w.klay_all_now().map_err(|e| e.0)?;
    let nv = m.n_vocab().map_err(|e| e.0)?;
    eprintln!("{threads} threads, loaded in {:.1} s (laid out in {laid:.1})", t0.elapsed().as_secs_f64());
    for a in args {
        if let Some(s) = a.strip_prefix("pass=") {
            time_passes(&mut m, s, nv, block)?;
        } else if let Some(s) = a.strip_prefix("text=") {
            score(&mut m, s, nv, block, &opt)?;
        }
    }
    Ok(())
}

fn main() {
    model::set_npu_env();
    model::pool::timer_1ms_if_asked();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(&args) {
        eprintln!("torc-recipe: {e}");
        std::process::exit(1);
    }
}
