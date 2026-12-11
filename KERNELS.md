# ToRc kernels: the speed tricks and where they live (KERNELS.md)

Read this before writing or changing a CPU kernel. A new kernel starts from the nearest kernel we already have, and gets
every trick in the table below that fits it, on both CPUs, in the same change. A trick found on one kernel goes to
every kernel it fits, then. Starting a kernel from first principles has cost us the same speed-up found twice.

[SPEC.md](SPEC.md) section 4 says what each kernel computes; this file says how they are made fast. The rules in
[CONTRIBUTING.md](CONTRIBUTING.md) still hold: a new path sits beside the old one behind a `TORC_*` switch listed in
[SWITCHES.md](SWITCHES.md), with a parity test.

## The rules every kernel keeps

- **Same bits.** Every path for a type gives the same bits as the others for the same row and vector, at any thread
  count and any block size. A trick may reorder integer work (it is exact) but never float work. `kernels/tests/parity.rs`
  pins it; a new kernel adds itself there.
- **Measured against the best sibling.** A kernel is done when it beats the best kernel of its family on the same CPU
  (the Q4_K laid-out kernels are the bar for 4-bit types), not when it beats the portable one.
- **Measured the steady way.** `bench_iq_grid`, `bench_q45k` and the other ignored benches in `parity.rs`, one thread,
  A and B binaries alternated at least three times. A laptop on battery or with other loads is noisy; the Snapdragon
  boxes repeat to within 1%.
- **Then the real model.** A kernel win only counts once `torc-run` with `TORC_PROF=1` shows it in the layer it feeds,
  with logits byte-identical to the old path (`dump=` and `torc-kl`), and the box regression passes. The benches
  reuse one matrix that stays in cache; a model streams each expert from RAM, between waits and the activation, so a
  bench gain arrives diluted (10 Dec: +40% on the IQ2_XXS kernel, -6% on the experts' time). The model is the
  scoreboard. Use `klayall` with `torc-run` so every layer is laid out before the timed tokens, as `torc-server` does.

## The tricks

| # | Trick | What it does | Where it lives now |
|---|---|---|---|
| 1 | Unpack once for many vectors | A row's block is unpacked once and used for every vector of a pass (up to 4, 8 or 16 by kernel). | Every `*_matmul` / `*_dotv` (ARM) and `*_pass` (x86) |
| 2 | SMMLA tiles (ARM) | 2 rows x 2 vectors per instruction, 4 rows a pass, vectors packed once per call (`pack_k`, `pack_q6`, `mmla_pack`). | Q4_0, Q8_0, IQ4_NL (`gemm_mmla_packed`), Q4_K/Q5_K (`gemm_q45k`), Q6_K (`gemm_q6k`), Q3_K (`gemm_q3_lay`), every IQ type (`gemm_iqg`; experts' down and dense matrices only, gate/up are not packed for it yet), IQ3_S's nibble copy (`gemm_iq3s_lay`), Q4_1, Q5_0, Q5_1, MXFP4 (`gemm_mmla_packed::<Q41 / Q50 / Q51 / MXFP4>`, a min on accumulators of its own) |
| 3 | Rows in lanes, 8 at a time (x86) | 8 rows transposed so each int32 lane is a row; a packed panel per thread with VNNI. Signed weights go in as w + 128 and 128 x the activation sums come off, so no sign ever goes onto the activations. | Q4_0, Q8_0, IQ4_NL, MXFP4, Q4_1, Q5_0, Q5_1 (`x86_gemm`, a min on its own chain), Q6_K, Q4_K/Q5_K (`x86::*_gemm8`), Q3_K and every IQ type (`x86mm::iq_gemm8`, from 16 vectors) |
| 4 | Laid out at load | Rows copied once at load into the order the kernel reads (4 rows interleaved), same bytes per weight, no unpacking left but a mask and a shift. | ARM: Q4_0 (`q4_0_repack4`, `TORC_Q4X4`), Q8_0 (`q8_0_lay4`), Q4_K/Q5_K, Q6_K, Q3_K (`lay.rs`, `TORC_KLAY`; non-expert matrices too, `TORC_KLAY_DENSE`); IQ3_S and IQ3_XXS as nibbles (`iq3s_lay4`, `iq3xxs_lay4`, `TORC_KLAY_IQ3`: IQ3_S on by itself where the file with the copies still fits in 80% of the RAM, IQ3_XXS only with `TORC_KLAY_IQ3=1`; 1.22x / 1.37x the bytes: IQ3_S's odd levels 1-15 and IQ3_XXS's eight grid levels, each with a sign, are 16 values, so lossless; IQ3_S one-vector kernel 4.2x, experts -25% on the IQ3 Qwen4, but that copy needs RAM the 32 GB boxes lack beside that model) |
| 5 | Rows in lanes for decode | 1-3 vectors against 4 laid-out rows, one row per lane, so the scales and the final sums are vector work. | ARM: Q4_0 (`q4x4_matmul`), Q8_0 (`x4_matmul`), Q4_K/Q5_K/Q6_K/Q3_K (`*_lay_matmul`) |
| 6 | R rows a pass for decode | 2 or 4 rows side by side against one vector, so their loads and sums overlap. Helps where a row is waiting on memory or a long chain; does nothing where the core is busy every cycle. | ARM: Q4_0, Q4_1, IQ4_NL (`*_dot_rows`); Q8_0 a row at a time on purpose (two rows lose the hardware prefetcher on long rows); x86: Q4_0 (`x86dot::rows_pass`). Tried on the ARM grid types: 2 rows -3% to +8% by type, 4 rows slower (their decode is bound by its instruction count) |
| 7 | Software prefetch for decode | Ask for the block a few blocks ahead, every 64-byte line. | x86: every `x86mm` pass (`ask_ahead`), `x86dot`, `x86::prefetch_block`; ARM: an option of `q4_0_dot_rows_var` only, off in the engine. Tried on the ARM IQ one-vector kernels (10 Dec, real model): 4 or 8 blocks ahead made the experts 25% slower, 16 no change; the Snapdragon's own prefetcher streams these rows (patch kept in the work notes) |
| 8 | Groups built in registers | A group's levels go straight from the grid words into a register (`set_epi64x` / `vcombine`), never through a byte array: narrow stores read back as a wide load stall the core. | ARM: grid types and IQ3_S's SMMLA kernel (`iqg_group_regs`); x86: grid types (`iqg_group_reg`), IQ1_M (`iq1m_group_reg`). IQ3_S's 1-4 vector kernels keep the byte array: built in registers they measured slower on both CPUs (ARM -6 to -9%) |
| 9 | Sign tables | Each 7-bit sign code read as eight bytes of -1 or 1 (`ksigns::KSIGNS64`), one load, then a multiply (ARM) or `sign_epi8` (x86), in place of spreading bits. IQ1_M's four shift bits use a 16-entry table (`SH16`). | ARM and x86: IQ2_XXS, IQ2_XS, IQ3_XXS (ARM since d413a28); x86: IQ1_M shifts |
| 10 | One scale, one multiply | Where a group of 32 has one scale, both halves are summed first and multiplied once (exact in int32). | ARM SMMLA (IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_XS); ARM decode (the same four); x86 needs none (one `wssd` a group already) |
| 11 | Rows unpacked once for many passes (x86) | For more than 8 vectors, each row's groups are unpacked once into registers kept in memory, and every 8-vector pass reads them. | x86: IQ2_XS, IQ3_XXS, IQ3_S, IQ1_M (`iq_rows_unpacked`, `TORC_X86_IQU`) |
| 12 | VNNI | `vpdpbusd` / `vpdpwssd` where the CPU has AVX-VNNI or AVX512-VNNI (on 256-bit registers). | x86: every kernel through `dp` / `wssd` |
| 13 | Signed activations, unsigned weights | Weights kept unsigned (or as levels), the sign or the offset moved to the activations or taken off afterwards with the block sums, so one `maddubs` / `sdot` does the work. | x86 and ARM: Q4_0, Q4_1, Q5_x, MXFP4, Q3_K, IQ types |
| 14 | Words in one load | A 32-bit field read with one unaligned load, not built from four indexed bytes: the compiler keeps the four byte loads and stitches them (the ARM IQ3_XXS group spent about 8 of its 58 instructions on it). Measure per type: it is not always a win. | ARM `iqg_group_regs` for IQ2_XXS and IQ3_XXS (IQ2_S, IQ3_S measured slower with it); x86 not measured yet |

Read the compiled loop (`cargo rustc --release -p torc-kernels --lib -- --emit asm`, then find the function by the
tables it loads and the `.loc` source lines) before guessing what a kernel spends its time on.

## Where each trick is missing

Checked against the dispatch in `model/src/layers/moe.rs` and the kernels on 10 Dec 2026. "-" means the trick does not
apply. A gap is a candidate, not a promise: it has to be measured.

| Type | ARM prompt (SMMLA, #2) | x86 prompt (#3) | ARM decode (#5 or #6) | ARM decode prefetch (#7) | Laid out at load (#4) |
|---|---|---|---|---|---|
| Q4_0 | yes | yes | yes | option, off | ARM yes |
| Q8_0 | yes | yes | 1 row by design (see below) | no | ARM layout exists, decode does not use it |
| Q4_1 | yes (`Q41`, default since 10 Dec) | yes | yes (#6) | no | no |
| Q5_0, Q5_1 | yes (`Q50`, `Q51`) | yes | **no** (1 row) | no | no |
| IQ4_NL | yes | yes | yes (#6) | no | no |
| MXFP4 | yes (`MXFP4`, its E8M0 scale) | yes | 1 row (2 and 4 rows a pass tried 10 Dec: same speed on gpt-oss, dropped) | no | no |
| Q3_K | yes | yes | yes (#5) | no | ARM yes |
| Q4_K, Q5_K | yes | yes | yes (#5) | no | ARM yes |
| Q6_K | yes | yes | yes (#5 laid out; else `q6k_dot_rows`) | no | ARM yes |
| IQ4_XS | yes | yes | **no** (1 row) | no | no |
| IQ3_S | yes (and over its nibble copy) | yes | yes over its nibble copy where RAM allows (`iq3s_lay_matmul`); else 1 row | no | nibble copy, automatic |
| IQ3_XXS | yes (and over its nibble copy) | yes | over its nibble copy with `TORC_KLAY_IQ3=1` (`iq3xxs_lay_matmul`); else 1 row | no | nibble copy, `TORC_KLAY_IQ3=1` only |
| IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M | yes | yes | **no** (1 row) | no | no |

x86 has no laid-out copies (#4) or rows-in-lanes decode (#5) for any type.

## What to try first

Ordered by what the models we serve spend their time on.

1. **ARM decode for the IQ types:** writing on the IQ3_XXS Qwen4 spends twice as long in its experts as the Q4_K_M
   does (its experts are IQ2_XXS gate/up and IQ3_S down). Done: the sign table (#9), one multiply per scale (#10),
   words in one load (#14), IQ3_S laid out as nibbles (#4, automatic where RAM allows). Tried without gain: rows a pass (#6).
   Tried and dropped: a prefetch (#7, slower). SMMLA over the copies too (`gemm_iq3s_lay`, `gemm_iq3xxs_lay`); the IQ3_XXS copy
   (+37% of those bytes) only with `TORC_KLAY_IQ3=1`: on UD-IQ2_M it gave nothing once warm.
2. **ARM SMMLA for MXFP4 (#2):** done 10 Dec (`MXFP4`, the E8M0 scale halved as `mxfp4_dotv` takes it).
3. **x86 prompt kernels (#3):** done 10 Dec for Q3_K, IQ4_XS, IQ3_S, the grid types (`iq_gemm8`, in-cache 1.1-1.6x at 16
   vectors, 1.2-2.5x at 64) and Q4_1/Q5_0/Q5_1 (`x86_gemm`, up to 1.85x / 3.3x / 2.9x). Below 16 vectors the IQ rows
   stay on `x86mm`: making 8 rows' groups and transposing them costs more than it saves there.
4. **Q5_0, Q5_1 prompt kernels on ARM (#2):** done 10 Dec, the way `Q41` does Q4_1 (`Q50` goes Q8_0's way as q - 16, `Q51`
   keeps its min apart; Flash Next's Q4_K_XL has Q5_1).
5. **x86 laid-out copies (#4, #5)** for the K-quants, if x86 decode measures short of its memory bandwidth.

Not gaps, by design: ARM Q8_0 decode goes a row at a time because two rows a pass lose the hardware prefetcher on
long rows (moe.rs `dot_rows`; Flash Next's MTP head and attention are Q8_0), and ARM decode has no software prefetch
because the hardware's does better (#7). Read the comment at the dispatch before calling something missing.

## Adding a kernel

0. **Know what the model runs.** `torc info model.torc` lists the expert matrices' types, but of layer 0 only; the
   load's `klay:` line counts the IQ3 types over every layer. A file named for one quant can keep its experts in
   others (the GSQ-RCO "IQ3_XXS" Qwen4 is mostly IQ2_XXS gate/up and IQ3_S down, with about 1 GB of IQ3_XXS in later
   layers), so speed up the kernels its time goes to.
1. **Find the nearest kernel** in the tables above: same block shape, same kind of levels (nibbles, grid, K-quant
   scales). Copy its structure, not just its maths.
2. **List the tricks it should get** from the table, for both CPUs. Write them in the commit or the PR.
3. **Parity test first:** add the type to `multi_vector_consistent_and_correct` and to the sibling test of the kernel
   you copied (`gemm_iqg_matches_portable`, `iqg_bit_identical`, ...), so the new path is pinned to the old one's bits.
4. **Behind a switch**, off by default, with a row in SWITCHES.md (CONTRIBUTING.md).
5. **Bench against the best sibling** with the ignored bench in `parity.rs` (add the type to it), A and B alternated.
6. **Real model:** `TORC_PROF=1` on the layer it feeds, logits byte-identical to the old path, box regression.
7. **Update this file:** the trick table and the missing table, in the same commit.
