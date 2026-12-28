//! recipe.rs - TORC_RECIPE: chosen matrices of the main model requantised in memory at load, to see what a file with
//! fewer bytes in the matrices every token reads would write like, without making the file.
//!
//! TORC_RECIPE=group=type[,group=type ...], with the groups of [`GROUPS`] or a tensor's own suffix (`ssm_out.weight`),
//! `@a-b` after a group for its layers a up to and including b only (`ssm_out@0-11=q4_k`), and the types q8_0, q6_k,
//! q5_k, q4_k and iq4_nl. A matrix the change would not make smaller stays as it is, so `mix=q8_0` turns only the BF16
//! mixers. The quantisers are ggml's without an importance matrix (kernels::quant::enc), and they start from the
//! file's own weights, not from the original model's: the accuracy is a little worse than a file made from the
//! original with an importance matrix would have.
//!
//! Everything after the load sees the new matrices as the file's: the laid-out copies (repack.rs) and the NPU's.

use format::{Result, err};

/// A group's name and the tensors in it, by suffix (`blk.<l>.` taken off).
const GROUPS: [(&str, &[&str]); 11] = [
    ("qkv", &["attn_qkv.weight"]),
    ("gate", &["attn_gate.weight"]),
    ("ssm_out", &["ssm_out.weight"]),
    ("attn_q", &["attn_q.weight"]),
    ("attn_k", &["attn_k.weight"]),
    ("attn_v", &["attn_v.weight"]),
    ("attn_out", &["attn_output.weight"]),
    ("shexp", &["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"]),
    (
        "mix",
        &[
            "hc_attn_down.weight",
            "hc_attn_up.weight",
            "hc_attn_inject.weight",
            "hc_ffn_down.weight",
            "hc_ffn_up.weight",
            "hc_ffn_inject.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
        ],
    ),
    ("ple", &["ple_key.weight", "ple_value.weight"]),
    ("head", &["output.weight"]),
];

const TYPES: [(&str, u32); 5] = [("q8_0", 8), ("q6_k", 14), ("q5_k", 13), ("q4_k", 12), ("iq4_nl", 20)];

/// One part of the recipe: the suffixes, the layers (None: all, and the tensors outside the layers) and the new type.
#[derive(Debug, PartialEq)]
pub struct Part {
    suffixes: Vec<String>,
    layers: Option<(u32, u32)>,
    ty: u32,
}

/// Fast mode's recipe (`TORC_RECIPE=fast`, which TORC_CPU_FAST sets unless the run gave one), for a Qwen4 file: its
/// BF16 mixers in Q8_0, the head in Q6_K, and the DeltaNet's q|k|v, its gate and attention's q in fewer bits. Only
/// matrices the file holds wider change, so a file made this way already, or a smaller one, loads as it is.
const FAST: &str = "mix=q8_0,head=q6_k,qkv=q5_k,gate=q4_k,attn_q=q4_k";

/// The recipe asked for: none when TORC_RECIPE is unset, empty or 0.
fn asked() -> Option<String> {
    crate::switches::get("TORC_RECIPE").filter(|v| !v.is_empty() && v != "0")
}

/// Whether a recipe is asked for.
pub fn on() -> bool {
    asked().is_some()
}

fn parse(s: &str) -> Result<Vec<Part>> {
    let bad = |p: &str| {
        err(format!(
            "TORC_RECIPE: {p}: group[@a-b]=type wanted, the group one of {} or a tensor's suffix, the type one of {}",
            GROUPS.map(|g| g.0).join(" "),
            TYPES.map(|t| t.0).join(" ")
        ))
    };
    let mut parts = Vec::new();
    for p in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let Some((what, ty)) = p.split_once('=') else { return bad(p) };
        let Some(&(_, ty)) = TYPES.iter().find(|t| t.0 == ty) else { return bad(p) };
        let (group, layers) = match what.split_once('@') {
            None => (what, None),
            Some((g, r)) => match r.split_once('-').map(|(a, b)| (a.parse(), b.parse())) {
                Some((Ok(a), Ok(b))) if a <= b => (g, Some((a, b))),
                _ => return bad(p),
            },
        };
        let suffixes = match GROUPS.iter().find(|g| g.0 == group) {
            Some(g) => g.1.iter().map(|s| s.to_string()).collect(),
            None if group.ends_with(".weight") => vec![group.to_string()],
            None => return bad(p),
        };
        parts.push(Part { suffixes, layers, ty });
    }
    Ok(parts)
}

/// The type the recipe gives tensor `name`: the last part that names it.
fn wanted(parts: &[Part], name: &str) -> Option<u32> {
    let (layer, suffix) = match name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
        Some((l, s)) => (l.parse::<u32>().ok(), s),
        None => (None, name),
    };
    let here = |p: &&Part| {
        p.suffixes.iter().any(|s| s == suffix)
            && p.layers.is_none_or(|(a, b)| layer.is_some_and(|l| (a..=b).contains(&l)))
    };
    parts.iter().rev().find(here).map(|p| p.ty)
}

/// The tensors TORC_RECIPE changes, as (index in the directory, new type), in the directory's order. A part of a
/// recipe the run wrote that changes nothing is an error, since it would be a test of nothing; fast mode's own recipe
/// takes what the file has, and leaves a model that is not a Qwen4 alone.
pub fn plan(tensors: &[format::Tensor]) -> Result<Vec<(usize, u32)>> {
    let Some(s) = asked() else { return Ok(Vec::new()) };
    let fast = s == "fast";
    if fast && !tensors.iter().any(|t| t.name == "output_hc_down.weight") {
        return Ok(Vec::new());
    }
    let parts = parse(if fast { FAST } else { &s })?;
    let mut out = Vec::new();
    let per = |ty: u32| kernels::dequant::block_geometry(ty).map_or(f64::MAX, |(b, q)| b as f64 / q as f64);
    for (i, t) in tensors.iter().enumerate() {
        let Some(ty) = wanted(&parts, &t.name) else { continue };
        let block = kernels::dequant::block_geometry(ty).map_or(1, |g| g.1 as u64);
        if t.n_dims == 2 && t.dims[0].is_multiple_of(block) && per(ty) < per(t.ty) {
            out.push((i, ty));
        }
    }
    for p in parts.iter().filter(|_| !fast) {
        let hit = |&(i, _): &(usize, u32)| wanted(std::slice::from_ref(p), &tensors[i].name).is_some();
        if !out.iter().any(hit) {
            return err(format!("TORC_RECIPE: {p:?} changes no matrix of this file"));
        }
    }
    Ok(out)
}

/// `data` (rows of `cols` weights of type `from`) as type `to`, the rows shared out over the threads.
pub fn requant(from: u32, data: &[u8], cols: usize, rows: usize, to: u32) -> Vec<u8> {
    use rayon::prelude::*;
    let (bs, qk) = kernels::dequant::block_geometry(to).expect("a recipe type");
    let (rb_in, rb_out) = (data.len() / rows, cols / qk * bs);
    let mut out = vec![0u8; rows * rb_out];
    out.par_chunks_mut(rb_out).enumerate().for_each_init(
        || vec![0f32; cols],
        |x, (r, o)| {
            kernels::ops::dequantize(from, &data[r * rb_in..(r + 1) * rb_in], x);
            kernels::quant::enc::encode(to, x, o);
        },
    );
    out
}

/// What the load prints: each tensor suffix's count, types and bytes before and after.
pub fn report(done: &[(String, u32, u32, u64, u64)], secs: f64) {
    let mut rows: Vec<(&str, u32, u32, usize, u64, u64)> = Vec::new();
    for (name, from, to, a, b) in done {
        let s = name.strip_prefix("blk.").and_then(|r| r.split_once('.')).map_or(name.as_str(), |r| r.1);
        match rows.iter_mut().find(|r| (r.0, r.1, r.2) == (s, *from, *to)) {
            Some(r) => (r.3, r.4, r.5) = (r.3 + 1, r.4 + a, r.5 + b),
            None => rows.push((s, *from, *to, 1, *a, *b)),
        }
    }
    let (mut a, mut b) = (0, 0);
    for r in &rows {
        eprintln!(
            "recipe: {} x{}: {} -> {}, {:.1} -> {:.1} MB",
            r.0,
            r.3,
            crate::weights::type_name(r.1),
            crate::weights::type_name(r.2),
            r.4 as f64 / 1e6,
            r.5 as f64 / 1e6
        );
        (a, b) = (a + r.4, b + r.5);
    }
    eprintln!(
        "recipe: {} matrices requantised in memory, {:.1} -> {:.1} MB in {secs:.1} s",
        done.len(),
        a as f64 / 1e6,
        b as f64 / 1e6
    );
}

#[cfg(test)]
mod tests {
    use super::{parse, wanted};

    #[test]
    fn a_recipe_reads_as_written() {
        let p = parse("qkv=q4_k,ssm_out@0-11=q4_k, mix=q8_0,ssm_out@5-5=q6_k,ple_key.weight=q5_k").unwrap();
        assert_eq!(wanted(&p, "blk.7.attn_qkv.weight"), Some(12));
        assert_eq!(wanted(&p, "blk.11.ssm_out.weight"), Some(12));
        assert_eq!(wanted(&p, "blk.12.ssm_out.weight"), None);
        assert_eq!(wanted(&p, "blk.5.ssm_out.weight"), Some(14), "the last part that names it");
        assert_eq!(wanted(&p, "output_hc_up.weight"), Some(8));
        assert_eq!(wanted(&p, "blk.1.ple_key.weight"), Some(13));
        assert_eq!(wanted(&p, "output.weight"), None);
        for bad in ["qkv", "qkv=q9", "what=q4_k", "qkv@3=q4_k", "qkv@4-3=q4_k"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
}
