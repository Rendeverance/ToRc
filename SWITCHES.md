# Environment switches

ToRc runs well with none of these set: every default is chosen for the machine it finds. An environment variable
always wins over a tuned value ([AUTOTUNE.md](AUTOTUNE.md)). The bits a model produces never depend on the performance settings
below; the ones that do change output say so.

Most of what is listed here you will never need. Each switch is marked with its kind:

- **setting**: something you might set for your machine or your files. The guides cover the ones that matter.
- **diagnostic**: prints or writes something to look at.
- **development**: a code path, the off switch for one, or a threshold, left in from development. You can run ToRc
  without any of them. I kept them because each is working code that may earn its place on hardware I haven't tried,
  and switching a path off is how a default gets checked against what it replaced.

The switches are read once, when the program starts, so changing one means starting it again.

## Threads and the pool

| Switch | Kind | What it does |
|---|---|---|
| `TORC_POOL` | development | worker pool implementation |
| `TORC_QOS` | setting | macOS only: `0` leaves the engine's threads in the class macOS gives them; by default they are marked as work someone is waiting for (user-initiated), so macOS doesn't schedule them as background work |
| `TORC_PIN` | setting | `0` leaves worker threads unpinned, `1` pins them; pinned by default on Windows only (Linux and macOS leave it to the OS); `1` pins on Linux too (experimental there, though a user has measured it faster on a Snapdragon X under Ubuntu), and changes nothing on macOS, which has no way to pin a thread. Unset, on Windows, Auto-tune's measured choice for the model is used when there is one (AUTOTUNE.md) |
| `TORC_DECODE_THREADS` | setting | threads a reply step uses (the decode width; default: the tuned `decode_threads`, else all). On a part with two threads a core, one a core can write faster while the prompt still reads on all |
| `TORC_SPREAD` | development | `0` uses CPUs 0..n instead of spreading over the fastest cores |
| `TORC_SPIN_US` | development | microseconds a worker spins before it parks (default 200) |
| `TORC_TIMER_1MS` | development | asks Windows for a 1 ms timer so short waits are not rounded up to ~15.6 ms |
| `TORC_GUIDED` | development | `0` turns guided scheduling of work items off |
| `TORC_HC_SWEEP`, `TORC_TOKEN_SHARE`, `TORC_AHEAD` | development | writing on ARM, all on by default, same bits: `TORC_HC_SWEEP=0` runs a Qwen4 mixer's steps as separate sweeps, `TORC_TOKEN_SHARE=1` splits a token's row chunks evenly instead of handing them out as threads get free, `TORC_AHEAD=0` stops a waiting thread from reading its next weights |
| `TORC_PASS_SWEEP` | development | `0`: a pass of 2 to 16 tokens (a written token and its drafts) on ARM goes back to a fork-join a step in the mixers, the DeltaNet and attention outputs and the experts, instead of joined sweeps; the same bits |
| `TORC_FLOW` | development | `0`: a fork-join per stage instead of flowing items between stages |
| `TORC_BLOCKED` | development | `0`/`1` overrides blocked item order (on by default on ARM64) |
| `TORC_DYN` | development | `0`/`1` overrides the dynamic work split (used where cores differ in speed) |

## Prompt blocks and batching

| Switch | Kind | What it does |
|---|---|---|
| `TORC_BLOCK` | setting | the prompt block size the server reads with (else the tuned value if it was measured from the same rule, else the rule: 512 on the CPU, 256 with the NPU, or 2048 with the NPU on the Qwen3.6-35B, the other Qwen3.5 / 3.6 MoE models and Qwen4, in memory or streamed from the disk (Flash Next only in memory), and 128 on two machines; Inkling 2: 512 on one machine, 256 on two; Gemma 4 and gpt-oss: 512) |
| `TORC_BLOCK_LONG` | setting | `b[,n]`: a prompt of n tokens or more (default 2048) is read in blocks of b. Without it, on two machines: a Qwen4 prompt of 3000 tokens or more is read in blocks of 2048 when the main machine runs `TORC_NPU_PIPE`'s overlap; else torc-tune's long-prompt block is used if it found one (a prompt of four such blocks or more) |
| `TORC_CHECKPOINT`, `TORC_CHECKPOINT_MIN` | development: `TORC_CHECKPOINT`; the rest setting | state checkpoints while reading a prompt (retry granularity; the fewest tokens worth one) |
| `TORC_LARGE_LAYERS` | setting | `a-b`: TORC_EXPERTS_LARGE copies only layers a..b (a two-machine Inkling's share; the rest stay untouched in the mapping) |
| `TORC_INK_RING` | development | Inkling: `0` keeps every position in the sliding-window layers' cache; by default they keep a ring of their window plus 5,120 positions (same bits; going back to a saved mark further than that reads the prompt again). Off with `TORC_GPU_ATTN` |
| `TORC_KV` | development | the attention cache's format: `f32`, `16` (sixteen-bit integers, a scale a row) or `8` (int8, a scale a row). Inkling (on the shared engine, fattn.rs, with its bias by distance and per-token sink): default `8` (`f32` keeps the numbers as computed, for a reference or a GPU path to match). The Qwen family: replaces its default (int8; sixteen bits for qwen4exp); not deepseek2. An f32 cache keeps attention on the CPU (the GPU tier takes 8 and 16) |
| `TORC_GEMM_MIN`, `TORC_PACKED_MIN` | development | from how many vectors the packed matrix kernels take over (same bits either way) |
| `TORC_X86_IQ8_MIN` | development | from how many vectors x86 IQ and Q3_K products go by a kernel with several rows in the lanes instead of the row kernels: 8 rows (default 16 vectors), or 16 rows on a CPU with AVX512-VNNI and not AVX-VNNI (default by type: 1 for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, 2 for IQ4_XS, 5 for Q3_K, 8 for IQ1_M). Needs VNNI; same bits either way |
| `TORC_MULTI`, `TORC_GROUPED`, `TORC_GROUPED_MAX` | development | multi-vector and grouped expert products |
| `TORC_MOE_FUSED` | development | `0`: a prompt block's experts by the step that shares each matrix out by rows, instead of a task taking a group of one expert's tokens through all of it (the default from 64 tokens on ARM with i8mm and on x86-64 with AVX2, when the block makes work enough for the threads); same bits |
| `TORC_RC`, `TORC_RC_WIDE` | development | rows per task in the row-split products |

## Kernels (per CPU)

| Switch | Kind | What it does |
|---|---|---|
| `TORC_DOT`, `TORC_DOTN` | development | dot-product kernel variant for router and dense rows |
| `TORC_KMM`, `TORC_KMM_MIN`, `TORC_KMM_X86_MIN` | development | K-quant matrix kernels and their thresholds |
| `TORC_MMLA`, `TORC_MMLA_MIN`, `TORC_MMLA8_MIN`, `TORC_MMLA_PANEL`, `TORC_VPANEL` | development | ARM i8mm (SMMLA) kernels and their thresholds (`TORC_MMLA_MIN`, the fewest vectors: 16 unless set, 6 for a prompt block's IQ4_NL experts). `TORC_MMLA8_MIN`, `TORC_MMLA_PANEL` and `TORC_VPANEL` act on Q4_1 and Q5_1 only |
| `TORC_Q4X4`, `TORC_Q4X4_EXPERTS`, `TORC_Q4X4_HEAD`, `TORC_Q4X4_MIN`, `TORC_Q4X4_MAX` | setting: `TORC_Q4X4`; the rest development | repacked Q4_0 layout for i8mm machines |
| `TORC_Q6_MIN` | development | from how many vectors Q6_K uses the matrix kernel |
| `TORC_VNNI`, `TORC_X86_WIDE`, `TORC_X86_IQU`, `TORC_X86_PF_BLOCKS` | setting: `TORC_X86_PF_BLOCKS`; the rest development | x86 kernel choices (`TORC_VNNI=0`: no VNNI, in either its AVX or its AVX-512 form, so the kernels on 512-bit registers are off too; `TORC_X86_IQU=0`: IQ2_XS, IQ3_XXS, IQ3_S and IQ1_M rows over more than 8 vectors make their groups again every 8 vectors instead of unpacking each row once; same bits); software prefetch distance in blocks (default 16, `0` off) |
| `TORC_IQG`, `TORC_IQG_MIN` | development | `TORC_IQG=0` keeps IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ1_M weights on the portable kernels instead of the vector ones (ARM and x86; same bits); `TORC_IQG_MIN`: from how many vectors ARM with I8MM uses their matrix kernel, which IQ3_S and IQ4_XS weights take too (default 4; `TORC_IQG=0` leaves those on their dot kernels) |
| `TORC_GDN`, `TORC_REC_ROWS` | development | `0` uses the portable DeltaNet step; state rows per recurrence item |
| `TORC_GDN_CHUNK` | development | KDA chunked-recurrence chunk in tokens (`0`, off: the sequential step, which is what a run reads by default; 32 the measured chunk; not bit-identical) |
| `TORC_REC_SIGMA` | development | `1`: Qwen4's delta-net state held scaled across a block's tokens (the idea is abliter8's Qwen4Snap35B); faster recurrence, not bit-identical (against the model's BF16 original the CPU path moves from 0.372 to 0.389 nats). On by default with the NPU, where it is 5% of the read; `0` turns it off |
| `TORC_MOE_DRC`, `TORC_MOE_GRC` | development | row chunking of the expert products |
| `TORC_HC_TILE`, `TORC_HC_FUSEQ`, `TORC_MIX`, `TORC_MIX_KB`, `TORC_MIX_SPLIT`, `TORC_MIX_MM`, `TORC_MIX_MM_MIN`, `TORC_MIX_PLANES`, `TORC_MIX_X86_ROWS` | setting: `TORC_MIX_MM`; the rest development | hyper-connection (Qwen4 and Flash Next) mixer kernels and tiling; `TORC_MIX_MM=0`: a prompt's mixer products without SMMLA (on by default on ARM with i8mm, same bits); `TORC_MIX_X86_ROWS=0`: one dot a (row, vector) on x86-64 instead of the rows kernel for a prompt (same bits; no effect, like `TORC_MIX_KB` and `TORC_MIX_SPLIT`, on a CPU with AVX512-VNNI and not AVX-VNNI, whose mixer kernel only `TORC_VNNI=0` turns off); `TORC_MIX_MM_MIN`: the shortest block whose tokens are paired for the SMMLA products (default 32; 2 also pairs a draft-check block, same bits); `TORC_MIX_PLANES=1` (ARM): the mixer products read the input at 8 bits a block, as llama.cpp's Q8_0 activations are, instead of ToRc's 24 (a third of the integer work; changes the bits of prompts and replies) |
| `TORC_QSA_GATHER` | development | `0` turns the QSA gather of the attention off (decode tokens and prompt blocks) |
| `TORC_CPU_FAST` | setting | `1`: fast mode on the CPU. The default stays bit-identical; this turns on the changes that read faster for a rounding-level cost, today Qwen4's int8 indexer (`TORC_QSA_IX=i8`), int8 attention (`TORC_ATTN_Q8=1`, ARM) and its mixers' input on one 8-bit plane (`TORC_MIX_PLANES=1`, ARM), each still settable on its own (`TORC_MIX_PLANES=0` for the three planes). And one change that costs more than rounding: a Qwen4 file's matrices that every written token reads are held in fewer bits (`TORC_RECIPE=fast`; `TORC_RECIPE=0` leaves the file as it is; the load takes 10 to 15 s longer; [ACCURACY.md](ACCURACY.md) has what it costs). `TORC_NPU=1` turns the first two on, and `TORC_REC_SIGMA=1`; with both modes on the mixers' plane comes from this one |
| `TORC_ATTN_FAST` | setting | `1`: attention scores over each query rounded to sixteen bits, an exact integer sum against the keys: faster at long context, and no longer bit-identical to the default (the scores differ by about 3e-5 of the largest). Off by default. For models with an 8-bit cache and heads of up to 256 |
| `TORC_QSA_IX` | development | `i8`: qwen4exp's indexer scores its pooled keys in int8 (each query head and each pooled key rounded to int8 with a scale of its own, the products integer sums; SDOT on ARM): faster at long context, and not the default's bits, since a pick can flip at a near tie. Off by default |
| `TORC_ATTN_Q8` | setting | `1` (ARM with dotprod; qwen4exp's sixteen-bit cache, once its indexer is picking positions): a token with a selection attends over an int8 copy of the keys and values with a scale per 32 numbers, the queries rounded the same way, the scores integer sums a block at a time, in one pass over the positions it picked (no pages). Faster at long context, and no longer bit-identical to the default (int8 rounding); a token still gives the same bits alone or in any block. The copy adds a little over half the cache's size, made as positions are first read. Off by default |
| `TORC_ATTN_Q8_F16` | development | `0` keeps `TORC_ATTN_Q8`'s value sums in f32 (by default, on a processor with fp16, they run in half precision, eight numbers to an instruction, widened to f32 every 64 positions; the bits differ between the two) |
| `TORC_ATTN_SMMLA`, `TORC_ATTN_SMMLA_MIN` | setting: `TORC_ATTN_SMMLA`; the rest development | packed fast scores on ARM with i8mm (with `TORC_ATTN_FAST=1`): a page goes to matrix order once for the item and the scores run on the matrix units, the same sums and the same bits; `TORC_ATTN_SMMLA=0` takes the dot kernels; the minimum is the fewest slots an item needs for the pack to pay (default 64) |
| `TORC_ATTN_F32`, `TORC_ATTN_F32_MIN`, `TORC_ATTN_TILE`, `TORC_ATTN_TILE_MIN` | setting: `TORC_ATTN_TILE`; the rest development | attention page conversion to f32 and tiling (the tiled path: ARM only, on by default for the Qwen3.6-35B's architecture, `TORC_ATTN_TILE=0` or `1` to choose) |
| `TORC_GGML_REF` | development | the kernel tests ask ggml itself as well: path to the harness `scripts/ggml_ref.sh` builds from a ggml checkout. Unset, those tests say so out loud and pass, so a machine without ggml still builds green |

## Memory and disk (models bigger than RAM)

| Switch | Kind | What it does |
|---|---|---|
| `TORC_CACHE_MB` | setting | expert cache budget (`0` off; a size streams the experts through a cache of that size, even for a file that fits, never bigger than the experts themselves; by default on when the model does not fit in memory, and on one x86 machine also when it fits only without Qwen4's n-gram table: the file, less Qwen4's n-gram table, has to be within 80% of the installed memory and within what is free at the load less 2 GB, or 4 GB with the NPU; the budget is then what is free less the rest of the model and 4 GB, or 6 GB with the NPU) |
| `TORC_MAPLESS` | setting | `0` keeps the model file mapped while the expert cache streams from it. By default the load copies the other tensors out and drops the mapping, because Windows slows every read of a file that is still mapped. A shard (`<model>.layers`) and `TORC_NPU=pure` keep the mapping. A mapless load doesn't warm the model first (`TORC_WARM` is ignored) |
| `TORC_ROW_CACHE` | setting | after a mapless load, how many rows of Flash Next's n-gram table are kept in memory once read from the file (default 1048576) |
| `TORC_NGRAM_RAM` | setting | `0` leaves the n-gram table on the disk even where the whole model would fit in memory (Qwen4's is 11.5 GB); its rows are read as they are needed. By default it is held when there is room for it. On x86 the experts are then held in the expert cache, as for a file that fits only without its table |
| `TORC_CACHE_LAYERS` | setting | `a-b`: the layers this machine loads ahead (expert cache warm set, NPU hot experts); on two machines each one's own half by default ([TWO-BOX.md](TWO-BOX.md)) |
| `TORC_IO`, `TORC_IO_THREADS`, `TORC_IO_DEPTH`, `TORC_IO_PIECE_KB`, `TORC_IO_SORT`, `TORC_IO_BUFFERED` | development: `TORC_IO`, `TORC_IO_BUFFERED`; the rest setting | how expert reads are issued ([EXPERT-CACHE.md](EXPERT-CACHE.md)) |
| `TORC_OWN`, `TORC_OWN_LARGE`, `TORC_OWN_PREFETCH` | development: `TORC_OWN`; the rest setting | an owned copy of the weights that are always in memory; that copy on large pages (it turns the copy on too); `0` turns the expert cache's read-ahead off |
| `TORC_LARGE_PAGES`, `TORC_EXPERTS_LARGE`, `TORC_KLAY`, `TORC_KLAY_DENSE`, `TORC_KLAY_HEAD`, `TORC_KLAY_LARGE`, `TORC_KLAY_LAZY`, `TORC_KLAY_Q6` | setting: `TORC_LARGE_PAGES`, `TORC_EXPERTS_LARGE`, `TORC_KLAY_LARGE`; the rest development | large pages for the expert cache (on by default on Windows, `0` turns them off), for the experts of a model that fits, and for the laid-out copies of K-quant matrices (ARM). `TORC_KLAY_HEAD=0` leaves a Q6_K output head as the file has it (it is laid out by default) |
| `TORC_KLAY_IQ4` | development | `1`: IQ4_NL matrices also held laid out, 4 rows at a time (ARM, no expert cache; the copy is the source's size and the original's pages are handed back; the same bits). Off by default |
| `TORC_KLAY_IQ3`, `TORC_KLAY_IQ2` | setting | IQ3_S and IQ3_XXS (`TORC_KLAY_IQ3`), and IQ2_XXS, IQ2_XS, IQ2_S and IQ1_M (`TORC_KLAY_IQ2`), matrices also held laid out as nibbles (ARM; the copies are 1.22x and 1.37x, and 2.1x, 1.9x, 1.7x and 2.5x the source), their products reading them (the same bits). Unset: on when the model file with the copies, less Qwen4's n-gram table, still fits in 80% of the installed memory (on a pipeline, each machine counts its own layers), the IQ3_S ones judged first, then the rest together; `1` forces them on, `0` off |
| `TORC_WARM`, `TORC_WARM_PROFILE` | setting: `TORC_WARM`; the rest development | reading the file into memory at load: `0` skips it, `1` forces it, `wait` does it before requests are taken (default: when the model fits); `TORC_WARM_PROFILE=0` skips warming the expert cache from the usage file |
| `TORC_READ_AHEAD`, `TORC_READ_AHEAD_BLOCK` | development | read-ahead of the next layer's likely experts (off by default) |
| `TORC_TAIL_SKIP` | setting | FAST MODE, changes output: `r` skips an expert that every token ranks r or lower (from 1) and that is not in RAM (off by default) |

## Two machines

| Switch | Kind | What it does |
|---|---|---|
| `TORC_PIPE`, `TORC_PIPE_SPLIT`, `TORC_PIPE_PULL`, `TORC_PIPE_TIMEOUT`, `TORC_PIPE_FALLBACK`, `TORC_PIPE_TOPK` | development: `TORC_PIPE_TOPK`; the rest setting | the layer pipeline over two machines ([TWO-BOX.md](TWO-BOX.md)); `TORC_PIPE_SPLIT` is read by the worker too, to know which layers it needs memory for; for Inkling 2 the split counts layer passes (default 26 of 48) and the prompt is read in blocks of 256 (unless `TORC_BLOCK` or the tune file says otherwise). `TORC_PIPE_TIMEOUT` (seconds, default 90, 0 for none) is the longest the main machine waits for a reply (or for a request to go out to a worker that has stopped reading), and the longest a worker waits for the rest of a request once its first bytes are in |
| `TORC_PIPE_BIND` | setting | on a worker: the address it listens on (default: every interface; a worker has no authentication) |
| `TORC_PIPE_DAMAGE` | diagnostic | two machines: `N` changes one byte of the Nth frame of rows this machine sends (a main machine's Nth request, a worker's Nth reply) after its check was made, to prove the frame check: the machine that reads it says the frame arrived damaged, and torc-server reconnects and goes on from its last checkpoint (a short prompt with none yet fails its request; torc-run stops) |
| `TORC_PIPE_TUNED` | development | on the main machine: `1` tunes both machines together (torc-tune tries each guided, pinning and reply-threads candidate on the worker too) and runs the worker with the values that tune chose, if they were measured with that worker; off by default until measured on every two-machine model ([TWO-BOX.md](TWO-BOX.md)) |
| `TORC_PIPESPEC` | development | `0` turns pipelined speculation off |
| `TORC_PIPE_BLOCKDRAFT` | setting | two machines, a Qwen4 file's drafts: checked several at a time as one block through both machines, in place of pipelined speculation's one token a pass. On by itself with `TORC_SLOTS` of 2 or more (two conversations then fill both machines: 58 to 61 tokens a second between them on two Snapdragon X boxes, 48 without it); `0` keeps speculation there, `1` uses blocks with one conversation too (37 against speculation's 45) |
| `TORC_EP`, `TORC_EP_MIN_N` | development | expert-parallel worker and the smallest block worth sending |
| `TORC_HEAD_SPLIT` | development | splits the output head across the machines |

## NPU (Snapdragon Hexagon, through a ggml build)

| Switch | Kind | What it does |
|---|---|---|
| `TORC_NPU`, `TORC_NPU_DIR`, `TORC_GEMMA_NPU` | setting | turns the NPU tier on (changes output: not bit-exact; prompts only, except that Qwen4's int8 attention and indexer scores, which it turns on, apply to replies too; `pure` runs Gemma 4 whole on the NPU); where the ggml build is; Gemma's NPU parts |
| `TORC_NPU_MIN_N`, `TORC_NPU_BLOCK`, `TORC_NPU_GROUP` | development | smallest block for the NPU; longest block per graph; layers per buffer (Gemma 4 whole on the NPU) |
| `TORC_NPU_DEV`, `TORC_NPU_BUF_MB` | development | the ggml device to open, by name (default `HTP0`); the largest NPU weight buffer in MiB (default 256 on Linux, `0` one buffer, the Windows default) |
| `TORC_NPU_MAX_MB` | development | the most weight bytes to put on the NPU, in MiB (default `0`, no limit): what is past it stays on the CPU. For a Linux driver that maps the NPU's buffers inside a small address window |
| `TORC_NPU_PROFILE`, `TORC_NPU_HOT`, `TORC_NPU_HOT_MIN`, `TORC_NPU_PAD` | setting: `TORC_NPU_PROFILE`, `TORC_NPU_HOT`; the rest development | hot experts on the NPU: a usage file to take them from (default: the one this machine keeps for the model, on one machine or two), how many a layer (none with Qwen4, unless `TORC_NPU_PIPE=0`: then 24; 32 with the Qwen3.6-35B and the other Qwen3.5 / 3.6 MoE models; 16 with the rest. More than 16 only on one machine, with the whole model in memory and 8 GB to spare; `0` none) |
| `TORC_NPU_ASYNC`, `TORC_NPU_GUIDED`, `TORC_NPU_WARM`, `TORC_NPU_Q8`, `TORC_NPU_HEAD`, `TORC_NPU_HELPER_PRIO` | development | scheduling and form of the NPU work |
| `TORC_NPU_WAIT_S` | setting | the longest wait for the NPU to answer, in seconds (default 30; `0` waits for ever, as before this switch). When a graph has no answer by then, the pass on the NPU fails or falls back to the CPU, and the CPU does the NPU's work from then on, until a restart. A call that the engine cannot leave (loading, starting a graph, and every graph of Gemma 4 whole on the NPU) ends the process instead, with a line that says why and exit code 4; one made while loading gets ten times as long |
| `TORC_NPU_TEST_MAP_MB`, `TORC_NPU_TEST_FAIL` | diagnostic | treats the NPU as refusing to map more than this many MB, to test the fallback to fewer hot experts; makes the N-th NPU graph of the process fail, to test what follows: `silent:N` never reports its end, `stuck:N` never returns from being started, `abort:N` has ggml give up on it, as it does when the DSP returns an error, `throw:N` has ggml throw, as it does when the driver will not map a buffer. `how:rec:N` and `how:att:N` count only the overlap's DeltaNet and attention layer graphs, `how:front:N` the attention layers' fronts. The graph that is hit is named on stderr |
| `TORC_NPU_PARCOPY` | development | `1`: a big NPU graph's copies in and out split over the pool (no gain measured; off) |
| `TORC_NPU_PIPE` | setting | Qwen4 with the NPU: whole layers run on the NPU, and a prompt block's two halves overlap, the NPU on one half's layer while the CPU runs the other half's experts. No hot experts go to the NPU, and `TORC_NPU_HOT` is not used. On by default for blocks of 128 tokens or more (a Snapdragon X reads 4k and 16k prompts 50 to 61% faster), but not for Flash Next, where it has not been measured: `1` turns it on there. `0` turns it off. Changes output, as the NPU does (0.382 nats against the BF16 original, 0.378 without it) |
| `TORC_NPU_ATT_SPAN` | development | with `TORC_NPU_PIPE`: an attention layer whose block reaches past this many positions runs on the CPU, which reads only the positions each token picked (default 32768; `0`: no limit) |
| `TORC_NPU_FRONT` | setting | Qwen4 with the NPU's overlap (`TORC_NPU_PIPE`): `1` runs the front of an attention layer (the first mix, the products of the indexer and of q / k / v) as an NPU graph too, beside the other half's experts. Off by default. Changes output, as the NPU does |
| `TORC_NPU_SHARE` | development | `0`: with `TORC_NPU_PIPE`, a prompt block's streams are copied to the NPU and back for every layer, instead of lying in memory that it and the CPU both use; same results |
| `TORC_NPU_CHECK` | setting | `0`: a DeltaNet layer's result from the NPU (and that of an attention layer's front, `TORC_NPU_FRONT`) is taken as it comes. By default the CPU makes the last 3 rows of its largest product too, and has the NPU run the layer again when they do not fit (1% of the reading speed) |
| `TORC_ECONOMY` | development | `1`: Qwen4 runs whole on the NPU, prompt and reply, and the CPU only looks up rows and moves data (`TORC_NPU` is then not needed, and not used). Slower than the CPU; for less load on it. It needs the room: a Snapdragon X1's NPU holds about 15 GiB, where a 2-bit Qwen4-35B fits whole and a 4-bit one does not (it stops at the load or its first prompt). One conversation, no pictures, no drafts on one machine, nothing saved to disk. Off by default. Changes output, as the NPU does. `TORC_NPU_BLOCK` is the longest block a graph takes (512; a shorter one reads slower and leaves more of the NPU's memory for a long context), and `TORC_NPU_CHECK` checks its products too: each is made twice, whole, a written token's included, so without it (`0`) reading and writing are about 1.7 times as fast, and now and then wrong |
| `TORC_ECONOMY_LAYERS`, `TORC_ECONOMY_CPU_ATTN` | development | economy mode: `a-b` puts only layers a to b (b not included) on the NPU and the rest on the CPU, and has to lie within a machine's own layers with two of them; `TORC_ECONOMY_CPU_ATTN=1` keeps the attention layers' mixers on the CPU, so their caches and masks take no NPU memory |
| `TORC_ECONOMY_DRAFTS`, `TORC_ECONOMY_PEND` | development | economy mode with every layer on the NPU and a file that carries its own draft block: `TORC_ECONOMY_DRAFTS=0` writes without drafts; `TORC_ECONOMY_PEND` is the most tokens kept of dropped draft blocks that may wait for the next NPU call before they are read in a call of their own (24 by default, `0`: never wait) |
| `TORC_ECONOMY_POOLMASK` | development | economy mode past the indexer's budget: `0` writes the attention mask of picked cells one cell at a time, as before; the default writes each picked pool as one row of its cells (the same mask, a quarter of the writes) |
| `TORC_ECONOMY_PROVE` | diagnostic | `torc-run` with `gen=` and `mtp=`, economy mode: `1` reads the reply again from the zero state a token a call, and says how many of its tokens that plain read picks too |
| `TORC_ECONOMY_TRACE`, `TORC_ECONOMY_HASH` | diagnostic | economy mode, on stderr: `TORC_ECONOMY_TRACE=1` the time of every NPU call, and which products made it run a graph again; `TORC_ECONOMY_HASH=1` a hash of what goes into and comes out of every call, to find where two runs part |
| `TORC_NPU_LAYER` | development | names by hand the parts of a Qwen4 layer that go in its NPU graph, separated by commas (default with the overlap `rec,hcl,moe,ix,att`; when given, the overlap needs `TORC_NPU_PIPE=1` as well). `rec`: a DeltaNet layer whole (products, convolution, recurrence, norm). `hcl` (with `rec` and the overlap): both of the layer's hyper-connection mixes too. `moe` (with `hcl`): the router logits and the shared expert too, so the CPU runs only the routed experts. `ix`: the indexer's key and query products (as Q8_0 copies). `att` (with `hcl`): an attention layer from the attention itself on, its first mix, indexer and q / k / v staying on the CPU. `hot` (with `moe`): the other half's tokens on hot experts go in the graph as well, not with an expert cache |
| `TORC_NPU_LAYER_CHECK` | development | `1`: with `TORC_NPU_LAYER=rec` and no overlap, each block also runs on the CPU path, and the largest differences are printed |
| `TORC_NPU_PIPE_ATT` | development | `1`: with the overlap and no `att` in `TORC_NPU_LAYER`, an attention layer leaves the second half's experts to run beside the next DeltaNet layer's graph (off by default: 2 to 4% slower) |
| `TORC_NPU_ROUTER` | setting | whether the NPU tier holds the routers and gives a prompt block's router logits: on by default for Qwen4 (qwen4exp), where it read a 13K prompt 5.7% faster (the routing can differ from the CPU path's at near ties); `0` keeps them on the CPU, `1` turns it on for the other models too (not measured there) |
| `TORC_NPU_EXACT`, `TORC_NPU_HOT_MB` | development | `TORC_NPU_EXACT=0`: IQ3_XXS and IQ3_S hot experts go to the NPU as Q8_0 copies (lossy) instead of the exact Q6_K copies they get by default; `TORC_NPU_HOT_MB=N`: the hot experts chosen by a budget of N MiB of NPU memory across all layers, the most used per MiB first and at most 64 a layer, instead of the same count in every layer (the budget form is abliter8's Qwen4Snap35B; off by default) |
| `TORC_NPU_NATIVE` | development | dense weights in Q4_K, Q5_K, IQ4_XS, BF16 and the other types a newer NPU runtime takes (GenieX v0.13.0) go up as they are instead of as Q8_0 copies (exact, and smaller) when the runtime says it takes them; `0` keeps the copies, `1` sends them whatever the runtime said |

## GPU (Vulkan, through wgpu; in the release zips, or built with the `gpu` feature)

| Switch | Kind | What it does |
|---|---|---|
| `TORC_GPU_ATTN` | setting | `1`: long prompt blocks' attention shared between the GPU and the CPU (not bit-exact, prompts only) |
| `TORC_GPU` | setting | the adapter, by a piece of its name (default: the first integrated GPU, else the first GPU) |
| `TORC_GPU_SHARE` | setting | the GPU's share of each block's work, 0..1 (default: learned per machine, GPU, kernel and attention shape, kept in the tune file) |
| `TORC_GPU_KERNEL` | development | `generic`: every shape on the generic kernel, to measure a shape's own kernel against it (default: the kernel `gpu.rs` lists for the shape) |
| `TORC_GPU_SLICE` | development | the most work (query heads x keys) in one GPU submission (default: about half a second of this GPU's measured speed) |
| `TORC_GPU_MIN`, `TORC_GPU_FROM` | development | smallest block it takes (32); fewest keys the block's last token must see (4096) |
| `TORC_GPU_SPLIT`, `TORC_GPU_WG` | development | a block's keys split into this many parts that run side by side (default: chosen per block, `1` no split); the workgroups the split aims for (64) |
| `TORC_GPU_CHECK` | setting | `1`: runs the GPU's tokens again on the CPU and prints the largest difference, the kernel and the slices |
| `TORC_GPU_STATS` | diagnostic | `1`: prints where the GPU tier's time went, every 256 blocks |

## Drafting (MTP) and serving

| Switch | Kind | What it does |
|---|---|---|
| `TORC_MTP`, `TORC_MTP_FILE`, `TORC_MTP_HEAD`, `TORC_MTP_FILL_FULL` | setting: `TORC_MTP`, `TORC_MTP_FILE`; the rest development | the most MTP drafts a pass (default 8, at most 16, `0` off); a separate MTP block file, or `self` for the block a Qwen4 (qwen4exp) file carries itself (a server takes that one without being asked and drafts with it, on one machine or as the main of two; `TORC_MTP=0` turns that off); draft head; full-block fill |
| `TORC_DRAFT`, `TORC_DRAFT_N`, `TORC_DRAFT_P`, `TORC_DRAFT_HEAD`, `TORC_DRAFTS` | setting: `TORC_DRAFT`; the rest development | Gemma's drafter (the path to its assistant model); drafts per pass; fixed threshold; its head; a file for the planner's calibration (torc-run only) |
| `TORC_STATUS` | setting | `1`: the server's own status page, at `/` on the server's port, and the numbers it draws at `/torc/status`: the model, how far the prompt being read has got, and the replies that went through it. This machine only, unless `TORC_STATUS_NET=1`. From this machine it answers only to localhost or a loopback address, so a reverse proxy on the same machine is refused |
| `TORC_STATUS_PORT` | setting | the status page on a port of its own, and not on the API's: on every network with `TORC_STATUS_NET=1`, this machine only otherwise, whatever `TORC_HOST` says. So the page can be open to the network while the API isn't |
| `TORC_STATUS_NET` | setting | `1`: other machines can open the status page too. On the API's port the server also has to listen on the network (`TORC_HOST`); on its own port (`TORC_STATUS_PORT`) this is all it takes |
| `TORC_STATUS_KEY` | setting | `1`: other machines need the API key to open the status page. A browser asks for it in its own login box (any user name, the key as the password); a client sends it as `Authorization: Bearer` or `x-api-key`. This machine never needs it, and with no `TORC_API_KEY` set other machines are refused |
| `TORC_STATUS_TEXT` | setting | `1`: the status page shows the end of each request, where the question usually is, and the start of its reply. The server says at start who can read them |
| `TORC_STATUS_CLIENT` | setting | `1`: the status page shows the address each request came from. The server says at start who can read them |
| `TORC_STATUS_NAMES` | setting | names for addresses on the status page, as `192.0.2.10=desk, 192.0.2.11=laptop`; an address not listed is shown as it is |
| `TORC_HOST` | setting | the address the server listens on (default: this machine only). Set `TORC_API_KEY` whenever it opens the server to a network. From this machine a GET (the model list, `/slots`, `/metrics`, the settings) is answered only to localhost, an IP address or a container's name for its host, so a web page that points its own name here reads nothing. With a key set, a proxy on this machine that passes on another name has to send the key with every request (`/health` is answered to all). A proxy that sends `Host: localhost` needs no key, so let the proxy itself ask who is calling |
| `TORC_API_KEY` | setting | the key another machine's requests must carry, as `Authorization: Bearer` or `x-api-key`. This machine's requests never need it |
| `TORC_MODEL_NAME` | setting | the model's name in the API: what `GET /v1/models` lists, what every reply carries as `model`, and the name on the status page. By default the name given as the server's fifth argument, else the file's name without `.torc`. Unlike that argument it leaves the engine's saved settings under the name they had |
| `TORC_CHAT_TEMPLATE` | setting | a Jinja file: the server writes its prompts with it instead of the model's own chat format. It is given what transformers gives a model's template (`messages`, `tools`, `add_generation_prompt`, `enable_thinking`, `reasoning_effort`, `eos_token`; `bos_token` is empty, as the server adds the model's first token itself), with `tojson`, `raise_exception`, `strftime_now` and the Python methods the makers' templates call. Only the prompt changes: a reply's tool calls are still read in the model's own format, and a reply starts as reasoning when the template's last turn opens a `<think>` block. A file that is no template stops the server at the start. Not read for Gemma 4, gpt-oss and Inkling 2 |
| `TORC_TEMPERATURE`, `TORC_TOP_P`, `TORC_TOP_K`, `TORC_MIN_P`, `TORC_PRESENCE_PENALTY`, `TORC_FREQUENCY_PENALTY` | setting | the server's own sampling, for clients that send none: each is used for a request that does not send that value, on all three APIs, and a value in the request always wins (`"temperature": 0` still asks for a greedy reply). With none set a request without a temperature is greedy, as before. A number out of range is not used, and the server says so at the start (temperature under 0, `top_p` or `min_p` outside 0 to 1, `top_k` under 1, a penalty outside -2 to 2) |
| `TORC_CANCEL_ON_CLOSE` | setting | `0`: a request whose client closes the connection is served to the end anyway. By default the server looks between prompt blocks, and every few tokens of a reply, and stops once the client has gone (what is read of the prompt is kept for a request that comes back with it). As llama-server does, a client that closes only its sending side and waits for the reply looks gone too; such a client needs `0` |
| `TORC_SLOTS` | setting | the chats held at once on one loaded model (default 1). Each slot keeps its own chat (one context's keys and values more per slot) and the slots take turns, so on one machine two chats write at about half the speed each. A new request goes to the slot that already holds its chat, else to a free one, else to the one idle longest. With Qwen4 over two machines (`TORC_PIPE`) two chats write about one and a half times as fast as one. `/slots` shows each slot |
| `TORC_SLOT_FAIR`, `TORC_SLOT_START` | setting | with `TORC_SLOTS`: `TORC_SLOT_FAIR=1` shares the model out by time and not by turns. By turns (the default) a chat that reads a long prompt takes a whole block for each token the others write, and they nearly stop; by time every chat at work gets the same share of the model, and a request starts `TORC_SLOT_START` ms (default 2000) ahead of the others, so its own first words come quickly. A long prompt waits while short requests keep arriving in two or more other slots, each inside its head start; a smaller `TORC_SLOT_START` shortens that. The replies are the same either way: only the order of the turns changes |
| `TORC_SLOT_BLOCK` | setting | with `TORC_SLOTS` on one machine: while another chat waits, a prompt is read this many tokens at a time (unset: in its usual blocks), so a waiting reply is held up for no longer than that takes. Smaller reads the prompt slower. On the CPU the reply is the same; with the NPU or the GPU tier on, a prompt read beside other chats may then differ from the same prompt read alone |
| `TORC_SLOT_SLICE` | setting | with `TORC_SLOTS` over two machines: how long (ms, default 1000) a prompt is read before a waiting chat gets a turn. Shorter lets a new chat start sooner and reads long prompts slower |
| `TORC_IDLE_SAVE`, `TORC_IDLE_SAVE_MIN` | setting | seconds without a request before the current chat's state is saved (default 60, `0` never); the fewest prompt tokens a one-message chat needs to be saved then (default 8192) |
| `TORC_MARKS`, `TORC_MARK_DIR` | setting | saved conversation states kept per machine (default 16) |
| `TORC_TOKENIZER`, `TORC_VOCAB_MAP`, `TORC_NGRAM_IDMAP` | setting | a vocabulary-sliced model's original tokenizer and id maps |
| `TORC_RECIPE` | setting | changes output: chosen matrices requantised in memory at load, so that a written token reads fewer bytes. `fast` (what `TORC_CPU_FAST` sets) is for a Qwen4 file: its BF16 mixers in Q8_0, the head in Q6_K, the DeltaNet's q\|k\|v in Q5_K, its gate and attention's q in Q4_K; only matrices the file holds wider change, and another model is left alone. `0`: none. A list of one's own (`qkv=q4_k,gate=q4_k,attn_q=q4_k,shexp=q4_k,mix=q8_0`, say) shows what a file made that way would write like (recipe.rs) |
| `TORC_HEAD` | setting | changes output: Gemma 4's output head at load (default `q4_0`; `q8_0`, or `file` for the file's own head) |
| `TORC_TUNE_LENS`, `TORC_TUNE_TEXT` | setting | torc-tune's prompt lengths and text |

## Pictures (the mmproj tower)

| Switch | Kind | What it does |
|---|---|---|
| `TORC_QWEN3VL_ROPE` | setting | `llama.cpp`: Qwen3 VL's rope pairs 61 and 62, which neither a picture's height nor its width takes, stay at 0 as in llama.cpp, for words too. By default they turn by the temporal position, as in Qwen's own code. The two angles are small (0.004 and 0.003 radians at position 10,000) |
| `TORC_MMPROJ` | setting | the vision projector (`mmproj-*.gguf`) a `torc-server` loads beside its model: requests may then carry pictures, as an OpenAI `image_url` part holding a `data:` URL. Without it a request with a picture is answered with 400, and a text-only request is served exactly as before |
| `TORC_VIT_GELU` | development | the picture tower's gelu: `tanh` (what the reference graph runs) by default, `erf` to compare against the exact curve |
| `TORC_VIT_MAX_TOKENS` | setting | the most prompt tokens one picture may cost (1024 by default): the ceiling that shrinks a large upload before the tower sees it. Raise it on a server whose context can hold a document page or a wide screenshot at full size |
| `TORC_VIT_DEEPSTACK` | development | `0`: the tower's deepstack planes are left out of the language model's layers, so the same picture is answered from the merger's rows alone (Qwen3-VL: projectors at tower blocks 8/16/24, added after language layers 0/1/2) |

## Diagnostics

| Switch | Kind | What it does |
|---|---|---|
| `TORC_PROF` | diagnostic | `1`: where the time goes, per phase |
| `TORC_TRACE` | diagnostic | `1`: one line per layer about the hidden state (to see where two runs part) |
| `TORC_DUMP` | diagnostic | a folder: each layer's state written there as `<layer>.f32`, to compare with a reference |
| `TORC_TRACE_ROUTES` | diagnostic | `1`: each token's best six experts with their router logits |
| `TORC_DUMP_ROUTER` | diagnostic | a folder: each layer's router logits for a block written there as `router<layer>.f32` (rows of tokens), to compare expert choices with a reference |
| `TORC_ROUTER_F32` | development | `1`: router logits from an f32 copy of the router, in place of the fp16 copy's sums (qwen4exp: f64 sums); faster, changes the bits (checked by KL) |
| `TORC_BENCH_NT`, `TORC_BENCH_OFF` | diagnostic | the kernel benches in `kernels/tests`: threads, and the first CPU they are pinned from |
| `TORC_METRICS` | diagnostic | server per-request timings |
| `TORC_ROUTES`, `TORC_NPU_PROFILE_OUT` | diagnostic | write every call's expert routes; write a usage file of expert counts |
| `TORC_PLANLOG`, `TORC_DRAFT_LOG`, `TORC_NPU_VERBOSE` | diagnostic | drafting planner and drafter logs; NPU detail |
| `TORC_MTP_TAIL` | development | a Qwen4 (qwen4exp) file's draft block reads the whole prompt before it drafts. `TORC_MTP_TAIL=n` has it read the last n tokens only (never less than its indexer's budget and a pool): a long prompt reads a few percent faster, and the block keeps fewer drafts after it, so the reply is written slower (measured at 16k: 14% slower). Drafts are checked by the whole model, so this never changes the reply |
| `TORC_MTP_FILLHASH` | diagnostic | hash of the MTP fill, for checking it |
| `TORC_ATTN_EXACT` | diagnostic | `1`: prompt attention in f64, the reference the faster paths' rounding is judged against (slow; changes the bits) |
| `TORC_REC_F32`, `TORC_KV16` | diagnostic | `1`: DeltaNet state in f32; attention cache at sixteen bits: tests of the rounding (both change the bits) |
| `TORC_KL_BUCKET`, `TORC_KL_FROM` | diagnostic | torc-kl: mean KL per bucket of positions; score from a position on |
