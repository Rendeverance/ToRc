//! passbench <model.torc> <tokens.int32> [prompt=N] [sizes=1,2,3,4,6,9] [passes=N] [same=N] [reads=N] [ctx=N]: what a
//! reply's passes of a few tokens cost (the token and its drafts, Model::verify), and whether their size changes a bit.
//!
//! It reads the first `prompt` tokens, then the ones after them in passes of each size, always from the same place and
//! three times round the sizes, and prints each size's median time over the last two rounds (with TORC_PROF=1 also its
//! phase tables, in milliseconds a pass). The first round pages the experts in. With same=N it also reads N tokens
//! after the prompt for each size and prints a hash of all their logits: once keeping every pass whole and once
//! keeping half of it, as a pass with a wrong draft does. show=1 prints every time.

use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

fn main() {
    model::set_npu_env();
    model::pool::timer_1ms_if_asked();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let text = |k: &str| args.iter().find_map(|a| a.strip_prefix(k));
    let num = |k: &str, d: usize| text(k).and_then(|v| v.parse().ok()).unwrap_or(d);
    let pos: Vec<&String> = args.iter().filter(|a| !a.contains('=')).collect();
    let [path, tokens] = pos[..] else {
        eprintln!("usage: passbench <model.torc> <tokens.int32> [prompt=N] [sizes=1,2,..] [passes=N] [same=N]");
        std::process::exit(2)
    };
    let (prompt, passes, same) = (num("prompt=", 1024), num("passes=", 24), num("same=", 0));
    let sizes: Vec<usize> =
        text("sizes=").unwrap_or("1,2,3,4,6,9").split(',').filter_map(|v| v.parse().ok()).filter(|&n| n > 0).collect();
    let raw = std::fs::read(tokens).expect("the tokens file");
    let tok: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let need = prompt + (passes * sizes.iter().max().unwrap()).max(2 * same) + 1;
    assert!(tok.len() >= need, "{} tokens in the file, {need} needed", tok.len());
    model::pool::init(num("threads=", 0));
    let mut m = model::Model::load(path, num("ctx=", need.next_multiple_of(4096)) as u32).expect("the model");
    m.w.klay_all_now().expect("the layout");
    let nv = m.n_vocab().expect("vocab");
    eprintln!("passbench: switches {}", model::switches::listed());
    // the prompt, read reads=N times from the start: the first one warms up
    for i in 0..num("reads=", 1).max(1) {
        m.clear_states();
        let t = Instant::now();
        m.prefill_blocks(&tok[..prompt], model::tune::block(), false, &mut |_, _| {}).expect("the prompt");
        println!("pass over the prompt, read {i}: {:.0} tokens/s", prompt as f64 / t.elapsed().as_secs_f64());
    }
    let mark = m.try_save_mark(0).expect("a mark");
    let back = |m: &mut model::Model| m.try_load_mark(&mark, 0).expect("the mark");
    let mut lg = vec![0.0f32; sizes.iter().max().unwrap() * nv];
    let mut pass = |m: &mut model::Model, p: usize, n: usize, keep: usize, hash: &mut u64| {
        m.verify(&tok[p..p + n], p as u32, &mut lg[..n * nv]).expect("a pass");
        m.commit(keep);
        for v in &lg[..if *hash == 0 { 0 } else { keep * nv }] {
            *hash = (*hash ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
        }
    };
    if passes > 0 {
        let tables = model::phase_tables();
        let zero = || tables.iter().flat_map(|t| t.2).for_each(|a| a.store(0, Relaxed));
        let mut ms: Vec<Vec<f64>> = vec![Vec::new(); sizes.len()];
        let mut ns: Vec<Vec<Vec<u64>>> =
            vec![tables.iter().map(|t| vec![0; t.2.len()]).collect::<Vec<_>>(); sizes.len()];
        for round in 0..3 {
            for (i, &n) in sizes.iter().enumerate() {
                back(&mut m);
                let mut p = prompt;
                zero();
                for _ in 0..passes {
                    let t = Instant::now();
                    pass(&mut m, p, n, n, &mut 0);
                    if round > 0 {
                        ms[i].push(t.elapsed().as_secs_f64() * 1e3);
                    }
                    p += n;
                }
                if round == 0 {
                    continue;
                }
                for (sum, t) in ns[i].iter_mut().zip(&tables) {
                    sum.iter_mut().zip(t.2).for_each(|(s, a)| *s += a.load(Relaxed));
                }
            }
        }
        for (i, &n) in sizes.iter().enumerate() {
            if num("show=", 0) > 0 {
                let each: Vec<String> = ms[i].iter().map(|v| format!("{v:.0}")).collect();
                println!("pass of {n}, each: {}", each.join(" "));
            }
            ms[i].sort_by(f64::total_cmp);
            let at = |f: f64| ms[i][((ms[i].len() - 1) as f64 * f) as usize];
            println!("pass of {n}: median {:.2} ms, tenth {:.2}, nine tenths {:.2}", at(0.5), at(0.1), at(0.9));
            for (sum, t) in ns[i].iter().zip(&tables).filter(|_| model::switches::on("TORC_PROF")) {
                let part = |(name, &v): (&&str, &u64)| format!("{name} {:.3}", v as f64 / 1e6 / (2 * passes) as f64);
                let parts: Vec<String> = t.1.iter().zip(sum).filter(|(_, v)| **v > 0).map(part).collect();
                if !parts.is_empty() {
                    println!("  {}: {}", t.0, parts.join(", "));
                }
            }
        }
    }
    for half in [false, true] {
        for &n in sizes.iter().filter(|_| same > 0) {
            back(&mut m);
            let (mut p, end, mut h) = (prompt, prompt + same, 0xcbf29ce484222325u64);
            while p < end {
                let k = if half { n.div_ceil(2) } else { n }.min(end - p);
                pass(&mut m, p, n, k, &mut h);
                p += k;
            }
            println!(
                "same: passes of {n}, {} kept: logits of {same} tokens {h:016x}",
                if half { "half" } else { "all" }
            );
        }
    }
}
