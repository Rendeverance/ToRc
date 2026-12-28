# ToRc kernels: the speed tricks and where they live (KERNELS.md)

Read this before writing or changing a CPU kernel. A new kernel starts from the nearest kernel ToRc already has, and gets
every trick in the table below that fits it, on both CPUs, in the same change. A trick found on one kernel goes to
every kernel it fits, then. Starting a kernel from first principles means finding the same speed-up twice.

[SPEC.md](SPEC.md) section 4 says what each kernel computes; this file says how they are made fast. The rules in
[CONTRIBUTING.md](CONTRIBUTING.md) still hold: a new path sits beside the old one behind a `TORC_*` switch listed in
[SWITCHES.md](SWITCHES.md), with a parity test.

## The rules every kernel keeps

- **Same bits.** Every path for a type gives the same bits as the others for the same row and vector, at any thread
  count and any block size. A trick may reorder integer work (it is exact) but never float work. `kernels/tests/parity.rs`
  pins it; a new kernel adds itself there.
- **Measured against the best sibling.** A kernel is done when it beats the best kernel of its family on the same CPU
  (the Q4_K laid-out kernels are the bar for 4-bit types), not when it beats the portable one.
- **Measured the steady way.** `bench_iq_grid`, `bench_q45k` and the other ignored benches in `parity.rs`, one thread, A
  and B binaries alternated at least three times; on ARM, `kernels/examples/iqgbench.rs` runs the many-token kernels at
  Qwen4's expert shapes, on weights that come from RAM as an expert's do, and `x86bench.rs` does so on x86-64. A laptop on battery or with other loads is
  noisy; the Snapdragon boxes repeat to within 1%.
- **Then the real model.** A kernel win only counts once `torc-run` with `TORC_PROF=1` shows it in the layer it feeds,
  with logits byte-identical to the old path (`dump=` and `torc-kl`), and the box regression passes. The benches
  reuse one matrix that stays in cache; a model streams each expert from RAM, between waits and the activation, so a
  bench gain arrives diluted (40% on a kernel can be 6% on the experts' time). The model is the
  scoreboard. Use `klayall` with `torc-run` so every layer is laid out before the timed tokens, as `torc-server` does.

## The tricks

| # | Trick | What it does | Where it lives now |
|---|---|---|---|
| 1 | Unpack once for many vectors | A row's block is unpacked once and used for every vector of a pass (up to 4, 8 or 16 by kernel). | Every `*_matmul` / `*_dotv` (ARM) and `*_pass` (x86) |
| 2 | SMMLA tiles (ARM) | 2 rows x 2 vectors per instruction, 4 rows a pass, vectors packed once per call (`pack_k`, `pack_q6`, `mmla_pack`). | Q4_0, Q8_0, IQ4_NL (`gemm_mmla_packed`; from 16 vectors, IQ4_NL from 6 in a prompt block's experts), Q4_K/Q5_K (`gemm_q45k`), Q6_K (`gemm_q6k`) (from 4 vectors; laid out, in a reply's passes and in dense products, from 2: `form_of`), Q3_K (`gemm_q3_lay`), every IQ type (`gemm_iqg`, from 4 vectors, for the experts' three matrices and dense ones), the grid types' nibble copies (`gemm_iq3s_lay`, `gemm_iq3xxs_lay`, `gemm_iq2_lay`), Q4_1, Q5_0, Q5_1, MXFP4 (`gemm_mmla_packed::<Q41 / Q50 / Q51 / MXFP4>`, a min on accumulators of its own) |
| 3 | Rows in lanes, 8 at a time (x86) | 8 rows transposed so each int32 lane is a row; a packed panel per thread with VNNI. Signed weights go in as w + 128 and 128 x the activation sums come off, so no sign ever goes onto the activations. | Q4_0, Q8_0, IQ4_NL, MXFP4, Q4_1, Q5_0, Q5_1 (`x86_gemm`, a min on its own chain), Q6_K, Q4_K/Q5_K (`x86::*_gemm8`), Q3_K and every IQ type (`x86mm::iq_gemm8`, from 16 vectors). With 16 rows a pass: #20 |
| 4 | Laid out at load | Rows copied once at load into the order the kernel reads (4 rows interleaved), same bytes per weight, no unpacking left but a mask and a shift. | ARM: Q4_0 (`q4_0_repack4`, `TORC_Q4X4`), Q8_0 (`q8_0_lay4`), Q4_K/Q5_K, Q6_K, Q3_K (`lay.rs`, `TORC_KLAY`; non-expert matrices too, `TORC_KLAY_DENSE`); IQ4_NL (Q4_0's layout, only with `TORC_KLAY_IQ4=1`); IQ3_S, IQ3_XXS and the IQ2 and IQ1_M types as nibbles (`iq3s_lay4`, `iq3xxs_lay4`, `iq2_lay4`; `TORC_KLAY_IQ3`, `TORC_KLAY_IQ2`), on by themselves where the file with the copies, less Qwen4's n-gram table, still fits in 80% of the RAM, IQ3_S judged first. The copies are bigger (1.22x IQ3_S, 1.37x IQ3_XXS, 1.7x IQ2_S, 1.9x IQ2_XS, 2.1x IQ2_XXS, 2.5x IQ1_M) and lossless: each type's signed levels are at most 16 values. Against one vector, 8 cores streaming from RAM, a gate goes at 154 to 190 GMAC/s laid out and 57 to 110 as the file has it |
| 5 | Rows in lanes for decode | 1-3 vectors against 4 laid-out rows, one row per lane, so the scales and the final sums are vector work. | ARM: Q4_0 (`q4x4_matmul`), Q8_0 (`x4_matmul`), Q4_K/Q5_K/Q6_K/Q3_K (`*_lay_matmul`), IQ4_NL (`x4_matmul`) |
| 6 | R rows a pass for decode | 2 or 4 rows side by side against one vector, so their loads and sums overlap. Helps where a row is waiting on memory or a long chain; does nothing where the core is busy every cycle. | ARM: Q4_0, Q4_1, IQ4_NL (`*_dot_rows`); Q8_0 a row at a time on purpose (two rows lose the hardware prefetcher on long rows); x86: Q4_0 (`x86dot::rows_pass`). Tried on the ARM grid types: 2 rows -3% to +8% by type, 4 rows slower (their decode is bound by its instruction count) |
| 7 | Software prefetch for decode | Ask for the block a few blocks ahead, every 64-byte line. | x86: every `x86mm` pass (`ask_ahead`), `x86dot`, `x86::prefetch_block`; ARM: an option of `q4_0_dot_rows_var` only, off in the engine. On the ARM IQ one-vector kernels 4 or 8 blocks ahead made the experts 25% slower, 16 no change; the Snapdragon's own prefetcher streams these rows |
| 8 | Groups built in registers | A group's levels go straight from the grid words into a register (`set_epi64x` / `vcombine`), never through a byte array: narrow stores read back as a wide load stall the core. | ARM: grid types and IQ3_S's SMMLA kernel (`iqg_group_regs`); x86: grid types (`iqg_group_reg`), IQ1_M (`iq1m_group_reg`). IQ3_S's 1-4 vector kernels keep the byte array: built in registers they measured slower on both CPUs (ARM -6 to -9%) |
| 9 | Sign tables | Each 7-bit sign code read as eight bytes of -1 or 1 (`ksigns::KSIGNS64`), one load, then a multiply (ARM) or `sign_epi8` (x86), in place of spreading bits. IQ1_M's four shift bits use a 16-entry table (`SH16`). | ARM and x86: IQ2_XXS, IQ2_XS, IQ3_XXS; x86: IQ1_M shifts |
| 10 | One scale, one multiply | Where a group of 32 has one scale, both halves are summed first and multiplied once (exact in int32). | ARM SMMLA (IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_XS); ARM decode (the same four); x86 needs none (one `wssd` a group already) |
| 11 | Rows unpacked once for many passes (x86) | For more than 8 vectors, each row's groups are unpacked once into registers kept in memory, and every 8-vector pass reads them. | x86: IQ2_XS, IQ3_XXS, IQ3_S, IQ1_M (`iq_rows_unpacked`, `TORC_X86_IQU`) |
| 12 | VNNI | `vpdpbusd` / `vpdpwssd` where the CPU has AVX-VNNI or AVX512-VNNI (on 256-bit registers; on 512-bit ones in `x86_512`, #20). | x86: every prompt kernel, in either form (`x86mm::vnni`: `dp` / `wssd`, `dp4` / `dp2` for the K-quants); Q4_0 against one vector (`x86dot`) with AVX-VNNI only |
| 13 | Signed activations, unsigned weights | Weights kept unsigned (or as levels), the sign or the offset moved to the activations or taken off afterwards with the block sums, so one `maddubs` / `sdot` does the work. | x86 and ARM: Q4_0, Q4_1, Q5_x, MXFP4, Q3_K, IQ types |
| 14 | Words in one load | A 32-bit field read with one unaligned load, not built from four indexed bytes: the compiler keeps the four byte loads and stitches them (the ARM IQ3_XXS group spent about 8 of its 58 instructions on it). Measure per type: it is not always a win. | ARM `iqg_group_regs` for IQ2_XXS and IQ3_XXS (IQ2_S, IQ3_S measured slower with it); x86 not measured yet |
| 15 | A group of tokens a task | Not in a kernel but around them: a prompt block's experts are cut into parts of at most 64 tokens, and one task takes a part through gate, up, the activation and the packing for down, 64 rows a kernel call, so nothing in between leaves the core's caches. | `experts_fused` in `model/src/layers/moe.rs` ([SPEC.md](SPEC.md) section 4), ARM with i8mm and x86 with AVX2, `TORC_MOE_FUSED` |
| 16 | Sums in registers across a row | A pass takes 4 rows and 8 vectors (2 x 4 SMMLA tiles), so the block's integer sums and the operands fit in registers, and the outputs are stored once at the end of the row. 16 rows go past the first 8 vectors, then past the next 8, so weights and vectors both come from L1 after their first pass. Short rows (the experts' down matrices) gain most. | ARM SMMLA: `gemm_rows` (Q4_K, Q5_K, Q6_K, Q3_K, every IQ type but IQ4_NL), `gemm_pos` (Q4_0, Q8_0, Q5_0, IQ4_NL, MXFP4; laid out or not). Q4_1 and Q5_1 stay on `gemm_mmla_tiles`: their mins' own sums do not fit beside these, and gate / up got slower |
| 17 | Operands kept from the first pass | Where the operands take work to make (grids, joined bits, rows not laid out), the first 8 vectors' pass stores them as it makes them and the later passes read them back. Made ahead in a loop of their own they were slower: the core overlaps the grid lookups with the products. | ARM: `Kept` (`gemm_rows`), `KeptPos` (`gemm_pos`) |
| 18 | Mins by SMMLA | Q4_K / Q5_K: a block's sum of min x activation sum is 64 x (mins . high) + (mins . low), the activation sums split into two signed bytes when the vectors are packed: two SMMLA and a shift for eight multiply-adds. | ARM: `min_sums` |
| 19 | Weights from RAM in their own order | The pass that first reads the weights goes through them in the order they lie in, even where another order would keep more in registers; out of order they came in at under half the speed. | ARM: `pos_pairs` (`first`) |
| 20 | 16 rows in 512-bit lanes (x86) | #3 with 16 rows and up to 8 vectors a pass: a weight register is loaded once for the 8 vectors, `vpdpbusd` broadcasts the activations itself, the integer sums stay in registers over a block, and the offset of the unsigned weights comes off once a block. Only where the CPU has AVX512-VNNI and not AVX-VNNI (Zen 4); the others keep #3. | x86: `x86_512::k_gemm16` (Q3_K, Q4_K, Q5_K, Q6_K, the IQ types), `x86_512::pos_gemm16` (Q4_0, Q8_0, Q4_1, Q5_0, Q5_1, IQ4_NL, MXFP4), called by `rows16` in `moe.rs` |
| 21 | Transposed before it is taken apart (x86) | The file's bytes are transposed, four rows a load, and the nibbles, extra bits and scales are taken apart afterwards, 16 rows an instruction: half the shuffles for a 4-bit type and no scalar work on the scales. | x86: `x86_512` (`quads`, `unpack`, `pos_unpack`) |
| 22 | Grid entries copied into place (x86) | A grid type's entries go from the table straight to their dwords among the 16 rows, by plain loads and stores, and the signs stay bits, applied to 64 weights at a time by a mask. Cheap enough to win from one vector on, so replies use it too. Keep the copy out of the AVX-512 function for the types where the comment says so. | x86: `x86_512` (`grid_block`, `grid_row`) |
| 23 | The next rows asked for in good time (x86) | A call asks for its first 16 rows, and while 16 rows are multiplied for the next 16, an even share before each pass, into the second cache. The processor's prefetchers follow 16 rows at once badly. | x86: `x86_512::Ahead` |
| 24 | Rows or tokens side by side in f64 (x86) | Qwen4's router, n-gram projections, betas and alphas are summed in f64 in column order, a chain no kernel may cut. 16 rows of a token, or 16 tokens of a row, go side by side, each in its own lane, so the chain's latency is shared. Only where `x86_512` runs. | x86: `x86_512hc` (`dbl_rows`, `dbl_tokens`, `bf16_x8`) |
| 25 | Four rows of four lanes (x86) | A mixer's row keeps four float sums. The first 16 weights of a block of four rows go in one register and the second 16 in another, so the four rows' lane sums leave `vpdpbusd` where the float steps want them, with nothing folded. Only where `x86_512` runs. | x86: `x86_512hc::mix_rows` |
| 26 | A few tokens through a whole mixer (x86) | Not in a kernel but around them: a prompt block's mixers take 64 tokens at a time, so the streams' copies stay in the last cache between the steps. Only where `x86_512` runs. | x86: `hc_mix` in `hc.rs` (`MIX_TILE`) |
| 27 | One sweep for a token's small steps (ARM) | Not in a kernel but around them: a written token's steps are tenths of a millisecond, so a fork-join between them costs much. Steps that follow each other run as stages of one sweep, and threads take the next chunk as they get free, so a core that is busy with something else holds nobody up. | `par_stages_dynamic` and `par_for_token` in `pool.rs`; `mix_token` in `hc.rs`, `rec.rs`, `attn.rs`, `moe.rs`. `TORC_HC_SWEEP`, `TORC_TOKEN_SHARE` |
| 28 | Weights read while waiting (ARM) | A thread that waits for the stage before reads the weights of its next item in the meantime, so they are in its cache when it starts. Close to the noise by itself. | `wait_reading` in `pool.rs`, `TORC_AHEAD` |
| 29 | (Row, vector) pairs side by side (ARM) | Where a pair's float steps form a chain (two fused steps a block that wait on each other, some 8 cycles), one pair at a time leaves most of the core idle: 4 rows of one vector, 2 rows of 2, or a row of 3 or 4 go together, each with its own accumulator, so the bits stay. | ARM: Qwen4's quantised mixers (`mix::neon::tile`: 88 -> 139 GMAC/s for 3 vectors; with FEAT_I8MM and 2 vectors or more `rows_pairs`: two rows and two vectors by SMMLA, the operands used as the zips make them) |
| 30 | A row widened once for a pass's tokens (ARM) | Widening a bf16 or fp16 row to f64 is more than half of the work for one vector, so 2 to 4 vectors take it together, their own values widened once before the rows. | ARM: Qwen4's bf16 mixers (`bf16_f64_pass`) and router (`router_pass`) in `hc.rs` |
| 31 | The library's exp, four at a time (ARM) | A gate's sigmoid calls the C library's `expf` for each float. The library computes it in f64 from a table of 32 entries and a cubic, so NEON does the same steps for four floats and rounds to the same bits; a check at first use against the system's own `exp` keeps it off where they differ. | ARM: the gates of Qwen4's mixers, attention and DeltaNet layers (`ops::sigmoids`, `ops::gate`) |

Read the compiled loop (`cargo rustc --release -p torc-kernels --lib -- --emit asm`, then find the function by the
tables it loads and the `.loc` source lines) before guessing what a kernel spends its time on.

## Where each trick is missing

Checked against the dispatch in `model/src/layers/moe.rs` and the kernels (the IQ4_NL row and the x86
line under the table again for 0.1.18). "-" means the trick does not apply. A gap is a candidate, not a promise: it has to be measured.

| Type | ARM prompt (SMMLA, #2) | x86 prompt (#3) | ARM decode (#5 or #6) | ARM decode prefetch (#7) | Laid out at load (#4) |
|---|---|---|---|---|---|
| Q4_0 | yes | yes | yes | option, off | ARM yes |
| Q8_0 | yes | yes | 1 row by design (see below) | no | ARM layout exists, decode does not use it |
| Q4_1 | yes (`Q41`, the default) | yes | yes (#6) | no | no |
| Q5_0, Q5_1 | yes (`Q50`, `Q51`) | yes | **no** (1 row) | no | no |
| IQ4_NL | yes (and over its layout, `gemm_x4`) | yes | yes (#5 laid out; else #6) | no | ARM, `TORC_KLAY_IQ4=1` only |
| MXFP4 | yes (`MXFP4`, its E8M0 scale) | yes | 1 row (2 or 4 rows a pass are no faster on gpt-oss) | no | no |
| Q3_K | yes | yes | yes (#5) | no | ARM yes |
| Q4_K, Q5_K | yes | yes | yes (#5) | no | ARM yes |
| Q6_K | yes | yes | yes (#5 laid out; else `q6k_dot_rows`) | no | ARM yes |
| IQ4_XS | yes | yes | **no** (1 row) | no | no |
| IQ3_S | yes (and over its nibble copy) | yes | yes over its nibble copy where RAM allows (`iq3s_lay_matmul`); else 1 row | no | nibble copy, automatic |
| IQ3_XXS | yes (and over its nibble copy) | yes | over its nibble copy where RAM allows (`iq3xxs_lay_matmul`); else 1 row | no | nibble copy, automatic |
| IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M | yes (and over their nibble copies) | yes | over their nibble copies where RAM allows (`iq2_lay_matmul`); else 1 row | no | nibble copy, automatic |

x86 has no laid-out copies (#4) for any type. Rows in lanes for a reply (#5) run only on a CPU with AVX512-VNNI and not
AVX-VNNI: the IQ types but IQ4_XS and IQ1_M go by the 16-row kernels from one vector on (#20, #22), and Qwen4's mixers
and f64 sums have kernels of their own there (#24, #25).

## What to try first

Ordered by what the models ToRc runs spend their time on.

1. **ARM decode for the IQ types:** writing on the IQ3_XXS Qwen4 spends twice as long in its experts as the Q4_K_M
   does (its experts are mostly IQ3_S, then IQ2_S, by layer). Done: the sign table (#9), one multiply per scale (#10),
   words in one load (#14), the grid types laid out as nibbles (#4, automatic where RAM allows). Tried without gain: rows a pass (#6).
   Tried and dropped: a prefetch (#7, slower). SMMLA over the copies too (`gemm_iq3s_lay`,
   `gemm_iq3xxs_lay`, `gemm_iq2_lay`), level with the file's own rows for a prompt.
2. **ARM SMMLA for MXFP4 (#2):** done (`MXFP4`, the E8M0 scale halved as `mxfp4_dotv` takes it).
3. **x86 prompt kernels (#3):** done for Q3_K, IQ4_XS, IQ3_S, the grid types (`iq_gemm8`, in-cache 1.1-1.6x at 16
   vectors, 1.2-2.5x at 64) and Q4_1/Q5_0/Q5_1 (`x86_gemm`, up to 1.85x / 3.3x / 2.9x). Below 16 vectors the IQ rows
   stay on `x86mm`: making 8 rows' groups and transposing them costs more than it saves there. With AVX512-VNNI,
   `x86_512` (#20 to #23) takes over from 1 to 8 vectors on, by type (`iq_from` in `moe.rs`).
4. **Q5_0, Q5_1 prompt kernels on ARM (#2):** done, the way `Q41` does Q4_1 (`Q50` goes Q8_0's way as q - 16, `Q51`
   keeps its min apart; Flash Next's Q4_K_XL has Q5_1).
5. **x86 laid-out copies (#4, #5)** for the K-quants, if x86 decode measures short of its memory bandwidth.

Not gaps, by design: ARM Q8_0 decode goes a row at a time because two rows a pass lose the hardware prefetcher on
long rows (moe.rs `dot_rows`; Flash Next's MTP head and attention are Q8_0), and ARM decode has no software prefetch
because the hardware's does better (#7). Read the comment at the dispatch before calling something missing.

## Adding a kernel

0. **Know what the model runs.** `torc info model.torc` lists the expert matrices' types, but of layer 0 only; the
   load's `klay:` line counts the IQ3 types over every layer. A file named for one quant can keep its experts in
   others, and in different ones from layer to layer (the GSQ-RCO "IQ3_XXS" Qwen4, of 40 layers: gate and up IQ3_S in 18,
   IQ2_S in 9, IQ2_XXS in 5, IQ2_XS in 4, IQ3_XXS in 3, IQ1_M in 1; down IQ3_S in 30, IQ2_S and IQ3_XXS in 4 each,
   IQ2_XS and IQ2_XXS in 1 each), so speed up the kernels its time goes to.
1. **Find the nearest kernel** in the tables above: same block shape, same kind of levels (nibbles, grid, K-quant
   scales). Copy its structure, not just its maths.
2. **List the tricks it should get** from the table, for both CPUs. Write them in the commit or the PR.
3. **Parity test first:** add the type to `multi_vector_consistent_and_correct` and to the sibling test of the kernel
   you copied (`gemm_iqg_matches_portable`, `iqg_bit_identical`, ...), so the new path is pinned to the old one's bits.
4. **Behind a switch**, off by default, with a row in SWITCHES.md (CONTRIBUTING.md).
5. **Bench against the best sibling** with the ignored bench in `parity.rs` (add the type to it), A and B alternated.
6. **Real model:** `TORC_PROF=1` on the layer it feeds, logits byte-identical to the old path, box regression.
7. **Update this file:** the trick table and the missing table, in the same commit.
