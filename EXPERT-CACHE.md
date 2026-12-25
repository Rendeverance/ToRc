# Expert cache

ToRc's cache for the routed experts of a model larger than RAM, on one machine or split over two. It is
`model/src/runtime/ecache_own.rs`, behind the interface in `model/src/runtime/ecache.rs`.

## What the engine asks of it

- `open(path, budget, io_threads, model id, ...)`: map (layer, expert) to its pack in the file (the file's EXPERTS
  records: each pack's offset, per-layer pack bytes), reserve `budget` bytes of slots, and start loading the experts
  this machine has used most (its usage file, below).
- `take(layer, ids)`: pointers to those experts' packs, loaded before it returns; good until the cache is asked again.
- `ask(layer, ids)` then `settle()`: `take` without the wait, with a flag per pack saying whether it is loaded yet, so
  the caller can work on the loaded ones while the rest come in; `settle` returns when they have.
- `plan(layer, ids)`: every expert a prompt block will ask for on this layer, over its coming requests, so that the
  first request's misses don't push out what the next one needs.
- `read_ahead(layer, ids, max)`: start loading the next layer's likely experts into slots no request holds.
- `held(layer, ids)`: which of them are loaded or loading (the fast mode's question; it changes nothing).
- `layer_slots(layer)`, `stats()`, `usage_flush()`: slots per layer; hits, misses, bytes read and time waited; the
  session's counts added to the usage file.

## Design

1. **One arena per slot size.** One allocation per distinct pack size, page-aligned (4 KiB), so every slot takes an
   unbuffered read straight from the file, with no copy through the OS page cache.
2. **Replacement: CLOCK with a frequency hint.** Every slot carries a little credit: a use adds to it, the sweeping
   hand spends it, and experts the usage file ranks hot start with more. When a pass over the layers asks for more
   experts than an arena holds, the arena evicts by layer distance instead: the slot whose layer comes round again
   last, with the experts the block has still to ask for on this layer (`plan`) going after everything else. A request's
   own slots, and slots with a read in flight, are never evicted.
3. **I/O: unbuffered reads.** On Windows they are overlapped (`FILE_FLAG_NO_BUFFERING` + `FILE_FLAG_OVERLAPPED`,
   `ecache_overlapped.rs`), started by the thread that asks for them, so the compute threads never share their cores
   with reader threads. On Linux the file is opened with `O_DIRECT` and reader threads (`TORC_IO_THREADS`) make
   positional reads. Where a Linux file system refuses `O_DIRECT` (tmpfs, some network and FUSE file systems) the
   server says so once and reads through the page cache instead, which costs a copy and nothing else.
4. **Request path.** `ask` assigns victims for the misses, queues their reads and returns every slot pointer with
   a ready mask; `settle` waits for the queued reads only. Read-ahead uses the same queue and never takes a slot a
   request holds. A failed read fails the request that needed it, and the expert is read again the next time it is
   asked for.
5. **Warm-up.** On open, the experts with the highest counts in the usage file are read in the background until the
   budget is full.
6. **Usage file.** Per machine and model file: `usage/<the first 16 bytes of the model id, in hex>` in ToRc's cache
   folder (`%LOCALAPPDATA%\torc`, else `$XDG_CACHE_HOME/torc`, else `~/.cache/torc`). Little-endian: `TORCUSE1`,
   the 32-byte model id, u32 layers, u32 experts per layer, then a u64 request count per (layer, expert), layer by
   layer. Each session adds its counts (`usage_flush`, and when the cache closes). The NPU's hot-expert files
   (`TORC_NPU_PROFILE`) use the same layout, with an all-zero model id. A model that fits in RAM has no cache, so with
   the NPU on, torc-server (and a two-machine worker) keeps this file itself, and the NPU's hot experts are chosen from
   it the next time the model loads. Qwen4 takes no hot experts unless `TORC_NPU_PIPE=0`.

The bytes in a slot are the file's, so on the CPU a model gives the same bits with the cache, without it, and on two
machines.

A prompt block goes through the cache whole, however long. With the NPU on, Qwen4 and the Qwen3.5 / 3.6 MoE
models keep their blocks of 2048 tokens when they stream: each expert is then read once for more tokens. (Flash Next
takes 256 when it streams.)

## Settings

`TORC_CACHE_MB=m` sets the budget (0 turns the cache off). By default the cache is on when the model does not fit in
memory. It fits when it takes no more than 80% of the installed memory, and no more than what is free at the load less 2
GB (4 GB with the NPU on); the system's file cache counts as free. Qwen4's and Flash Next's n-gram table is not counted,
because a token reads only a few rows of it, and a machine of two counts its own layers alone. When only the free memory
is short, the server says so. On one x86 machine a model that fits only without that table (Qwen4 Q4_K_M on 32 GB) goes
through the cache as well, with room for all of its experts where the memory allows: on a Ryzen laptop it read and wrote faster that
way than from the mapped file. The budget is the free memory less the weights that are always resident (on one machine of
two, its own layers' share and 1 GB) and 4 GB (6 GB with the NPU on), never under 2 GB and never more than the
experts take. Every layer gets the same share of it, and what the layers of small experts have no use for goes to the
others. On a Mac ToRc doesn't read the free memory yet, so the default there is the 2 GB: on a 16 GB M2 the 35B at Q4
read and wrote as fast with it as with 4 or 8 GB, and with the cache off it read prompts at a quarter of the speed.
`TORC_IO_PIECE_KB` (read size, default the whole slot), `TORC_IO_DEPTH` (reads in flight, default 64) and `TORC_OWN_PREFETCH=0` (no
read-ahead) tune the reads. On Windows the reads are overlapped, and `TORC_IO_THREADS` only matters with
`TORC_IO=threads`. `TORC_IO_BUFFERED=1` reads through the page cache on either system, for comparing the two.
