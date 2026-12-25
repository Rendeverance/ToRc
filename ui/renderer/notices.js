// notices.js - the engine's own lines that change how a loaded model runs or what it can do, said in the side pane:
// a model read from the disk, an NPU or a GPU that is not used, a vision file that does not fit. The rest of what it
// prints is in Settings > Log.

// Each line looked for, what it is about, and what the pane says for it.
const NOTICES = [
  [
    /^memory: this model needs ([\d.]+) GB held in memory and ([\d.]+) GB is free now/,
    'memory',
    (m) =>
      `Read from the disk, which is slower: it needs ${m[1]} GB of memory and some to spare, and ${m[2]} GB was ` +
      'free. Close other programs and load it again to hold it in memory.',
  ],
  [
    /^tune: this machine's settings for this model were measured on an older ToRc/,
    'tune',
    () => 'Auto-tuned on an older ToRc. Those settings are still used, but Auto-tune may find faster ones now.',
  ],
  [
    /^npu: not used: cannot load .*ggml/,
    'npu',
    () => 'The NPU is not used: it needs GenieX, which isn’t on this machine. Install it, then load again.',
  ],
  [
    /^npu: the runtime takes \d of 12 wider weight types/,
    'geniex',
    () =>
      'The GenieX on this machine is an older one. The NPU works, but Qwen4 reads much faster with GenieX 0.13 or ' +
      'later.',
  ],
  [/^npu: not used: (?!cannot load .*ggml)/, 'npu', () => 'The NPU is not used: the CPU reads the prompts.'],
  [
    /^npu: stopped using the NPU/,
    'npu',
    () => 'The NPU stopped working: the CPU has its work until the model is loaded again.',
  ],
  [/this build has no GPU tier/, 'gpu', () => 'The GPU is not used: this engine was built without the GPU feature.'],
  [/^gpu attention: off/, 'gpu', () => 'The GPU is not used: the CPU reads the prompts.'],
  [
    /TORC_MMPROJ=.*does not go with this model/,
    'vision',
    () => 'No pictures: the vision file does not go with this model.',
  ],
  [/TORC_MMPROJ=.*could not be read/, 'vision', () => 'No pictures: the vision file could not be read.'],
  [
    /the worker's context is (\d+), ours (\d+)/,
    'worker',
    (m) =>
      `The second machine has a context of ${num(m[1])}, this one ${num(m[2])}: longer chats will fail. Load the ` +
      'model there with the same context.',
  ],
];

// Whether the engine has said something about the NPU ('npu'), the GPU ('gpu') and so on since it was loaded.
const noticed = (about) => S.notices.some((n) => n.about === about);

// A line the engine printed: kept for the pane when it is one of NOTICES, the last about each thing.
function noteLine(text) {
  const line = text.trim();
  // the engine tries the NPU again with fewer experts on it: what it said of the last try no longer holds
  if (/^npu: with .*; trying /.test(line)) S.notices = S.notices.filter((n) => n.about !== 'npu');
  for (const [wanted, about, say] of NOTICES) {
    const m = line.match(wanted);
    if (!m) continue;
    S.notices = S.notices.filter((n) => n.about !== about).concat({ about, text: say(m), line });
    if (S.chat) renderPane();
    return;
  }
}

// The last thing the engine said, out of what was printed: not a tool server's line, nor the tail of a panic.
function lastLine(lines) {
  const servers = S.servers.map((s) => `${s.name}: `);
  const own = lines.map((l) => l.trimEnd()).filter((l) => l && !/^(\s|note: )/.test(l));
  const last = own.filter((l) => !servers.some((s) => l.startsWith(s))).pop() || '';
  return last.length > 300 ? `${last.slice(0, 299)}…` : last;
}
