//! torc-kld: ToRc scored against a llama.cpp KL-divergence base file (llama-perplexity --kl-divergence-base), by
//! llama.cpp's own method, so ToRc's numbers sit in the same table as llama.cpp's quants.
//!
//!   torc-kld tokens <base.kld> <dir>          each chunk's tokens into <dir>/c<i>.int32 (n_ctx tokens each)
//!   torc-kld score <base.kld> <dir> [chunks]  <dir>/d<i>.f32 (torc-run dump= of c<i>.int32) against the base
//!
//! The base holds, for every chunk of n_ctx tokens, the log-probabilities of positions n_ctx/2 .. n_ctx-2 (the second
//! half, so every scored position has at least n_ctx/2 tokens before it), each row as uint16s over the 16 nats below
//! the top with a float scale and offset. The statistics are perplexity.cpp's kl_divergence(): the same sums in the
//! same precisions (float log-softmax with a double sum of expf, KL summed over the base's tokens above -16 nats).

use std::io::Read;

struct Base {
    n_ctx: usize,
    n_vocab: usize,
    n_chunk: usize,
    tokens: Vec<i32>,
    rows_at: u64,
}

fn open(path: &str) -> (Base, std::fs::File) {
    let mut f = std::fs::File::open(path).expect("base file");
    let mut head = [0u8; 20];
    f.read_exact(&mut head).expect("base head");
    assert_eq!(&head[..8], b"_logits_", "not a llama.cpp KL base file");
    let int = |i: usize| i32::from_le_bytes(head[i..i + 4].try_into().unwrap()) as usize;
    let (n_ctx, n_vocab, n_chunk) = (int(8), int(12), int(16));
    let mut tb = vec![0u8; n_chunk * n_ctx * 4];
    f.read_exact(&mut tb).expect("base tokens");
    let tokens = tb.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    (Base { n_ctx, n_vocab, n_chunk, tokens, rows_at: 20 + (n_chunk * n_ctx * 4) as u64 }, f)
}

#[derive(Default)]
struct Sums {
    nll: f64,
    nll2: f64,
    nll_base: f64,
    nll_base2: f64,
    nll_nll_base: f64,
    kld: f64,
    kld2: f64,
    p_diff: f64,
    p_diff2: f64,
    p_diff4: f64,
    max_p_diff: f32,
    same_top: usize,
    count: usize,
}

/// perplexity.cpp's log_softmax against one base row (scale, min_log_prob, then n_vocab uint16s): the position's KL
/// and probability difference, with the sums added to `s`.
fn one(logits: &[f32], base: &[u16], tok: usize, s: &mut Sums) -> (f64, f32) {
    let n_vocab = logits.len();
    let mut max_logit = logits[0];
    let mut imax = 0;
    for (i, &l) in logits.iter().enumerate().skip(1) {
        if l > max_logit {
            max_logit = l;
            imax = i;
        }
    }
    let mut sum_exp = 0.0f64;
    for &l in logits {
        sum_exp += (l - max_logit).exp() as f64;
    }
    let log_sum_exp = sum_exp.ln() as f32;
    let scale = f32::from_bits(base[0] as u32 | (base[1] as u32) << 16);
    let min_log_prob = f32::from_bits(base[2] as u32 | (base[3] as u32) << 16);
    let b = &base[4..4 + n_vocab];
    let nll = max_logit + log_sum_exp - logits[tok];
    s.nll += nll as f64;
    s.nll2 += (nll * nll) as f64;
    let nll_base = -(scale * b[tok] as f32 + min_log_prob);
    s.nll_base += nll_base as f64;
    s.nll_base2 += (nll_base * nll_base) as f64;
    s.nll_nll_base += (nll * nll_base) as f64;
    let top = max_logit + log_sum_exp;
    let mut sum = 0.0f64;
    let mut imax_base = 0;
    let mut p_log_base_max = 0.0f32;
    for i in 0..n_vocab {
        let p_log_base = scale * b[i] as f32 + min_log_prob;
        if i == 0 || p_log_base > p_log_base_max {
            p_log_base_max = p_log_base;
            imax_base = i;
        }
        if p_log_base > -16.0 {
            let p_base = p_log_base.exp();
            sum += (p_base * (p_log_base - logits[i] + top)) as f64;
        }
    }
    s.kld += sum;
    s.kld2 += sum * sum;
    s.count += 1;
    s.same_top += (imax == imax_base) as usize;
    let p_diff = (-nll).exp() - (-nll_base).exp();
    s.p_diff += p_diff as f64;
    let d2 = (p_diff * p_diff) as f64;
    s.p_diff2 += d2;
    s.p_diff4 += d2 * d2;
    s.max_p_diff = s.max_p_diff.max(p_diff.abs());
    (sum, p_diff)
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: torc-kld tokens <base.kld> <dir> | torc-kld score <base.kld> <dir> [chunks]");
        std::process::exit(2);
    }
    let (base, mut f) = open(&a[2]);
    let dir = std::path::Path::new(&a[3]);
    eprintln!("base: {} chunks of {} tokens, vocabulary {}", base.n_chunk, base.n_ctx, base.n_vocab);
    if a[1] == "tokens" {
        std::fs::create_dir_all(dir).expect("dir");
        for c in 0..base.n_chunk {
            let t = &base.tokens[c * base.n_ctx..(c + 1) * base.n_ctx];
            let b: Vec<u8> = t.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(dir.join(format!("c{c}.int32")), b).expect("write tokens");
        }
        return;
    }
    let chunks: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(base.n_chunk).min(base.n_chunk);
    let first = base.n_ctx / 2;
    let rows = base.n_ctx - 1 - first;
    let nv = 2 * base.n_vocab.div_ceil(2) + 4;
    let mut s = Sums::default();
    let (mut klds, mut pds) = (Vec::new(), Vec::new());
    let mut brow = vec![0u16; nv * rows];
    let mut lrow = vec![0f32; base.n_vocab];
    use std::io::{Seek, SeekFrom};
    for c in 0..chunks {
        f.seek(SeekFrom::Start(base.rows_at + (c * rows * nv * 2) as u64)).expect("seek");
        // SAFETY: the u16s viewed as bytes
        f.read_exact(unsafe { std::slice::from_raw_parts_mut(brow.as_mut_ptr().cast::<u8>(), brow.len() * 2) })
            .expect("short base");
        let mut d = std::fs::File::open(dir.join(format!("d{c}.f32"))).expect("dump");
        d.seek(SeekFrom::Start((first * base.n_vocab * 4) as u64)).expect("seek dump");
        let t = &base.tokens[c * base.n_ctx..(c + 1) * base.n_ctx];
        for r in 0..rows {
            // SAFETY: as above
            d.read_exact(unsafe { std::slice::from_raw_parts_mut(lrow.as_mut_ptr().cast::<u8>(), lrow.len() * 4) })
                .expect("short dump");
            let (k, p) = one(&lrow, &brow[r * nv..(r + 1) * nv], t[first + r + 1] as usize, &mut s);
            klds.push(k);
            pds.push(p as f64);
        }
        let n = s.count as f64;
        eprintln!("[{}] mean KLD {:.6} same top {:.3}%", c + 1, s.kld / n, 100.0 * s.same_top as f64 / n);
    }
    // the report, as perplexity.cpp prints it
    let n = s.count as f64;
    let sd = |sum: f64, sum2: f64| ((sum2 / n - (sum / n).powi(2)) / (n - 1.0)).max(0.0).sqrt();
    let ppl = (s.nll / n).exp();
    let ppl_base = (s.nll_base / n).exp();
    println!("chunks {chunks}, positions {}", s.count);
    println!("Mean PPL(Q)  : {ppl:.6} (base {ppl_base:.6}), ratio {:.6}", (s.nll / n - s.nll_base / n).exp());
    println!("Mean ln(PPL(Q)/PPL(base)): {:.6}", s.nll / n - s.nll_base / n);
    println!("Mean    KLD: {:.6} ± {:.6}", s.kld / n, sd(s.kld, s.kld2));
    println!("Maximum KLD: {:.6}", klds.iter().cloned().fold(f64::MIN, f64::max));
    println!("99.9%   KLD: {:.6}", pct(&mut klds, 0.999));
    println!("99.0%   KLD: {:.6}", pct(&mut klds, 0.99));
    println!("Median  KLD: {:.6}", pct(&mut klds, 0.5));
    println!("Mean    Δp: {:.3} ± {:.3} %", 100.0 * s.p_diff / n, 100.0 * sd(s.p_diff, s.p_diff2));
    println!("Maximum Δp: {:.3}%", 100.0 * s.max_p_diff);
    println!("RMS Δp    : {:.3} %", 100.0 * (s.p_diff2 / n).sqrt());
    println!("Same top p: {:.3} %", 100.0 * s.same_top as f64 / n);
    let _ = (s.nll2, s.nll_base2, s.nll_nll_base, s.p_diff4, pct(&mut pds, 0.5));
}
