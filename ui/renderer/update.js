// update.js - the update check: its group in Settings, the question asked once, and the look at start. It stays off
// until the user turns it on; off, ToRc never asks GitHub anything (the shell refuses the calls too).

// what the check sends, as the question and Settings both say it: the address any web request shows, and the version
const UPDATE_SENDS = 'GitHub sees your internet address and which ToRc you have, never your chats, models or settings.';
const UPDATE_WHY =
  `Each time ToRc starts, it asks GitHub for the number of the newest version. ${UPDATE_SENDS} Nothing is installed ` +
  'until you press Install. ToRc then downloads the new version, checks it against the hashes published with it, and ' +
  'replaces its own program files. Off, ToRc does not check.';

async function checkUpdate() {
  const r = await window.torc.updateCheck();
  S.update = r;
  return r;
}

function updateText(r) {
  if (!S.settings.updateCheck) return 'Checking is off';
  if (!r) return 'Not checked yet';
  if (!r.ok) return r.error || 'The check failed';
  if (r.installed) return `ToRc ${r.installed} is in place. Restart to use it`;
  if (!r.newer) return `Up to date (${r.current})`;
  const found = `ToRc ${r.latest} is out. You have ${r.current}`;
  // a copy that cannot update itself (built from source, or no zip for this system)
  return r.portable && r.zip ? found : `${found}. Get it from github.com/Rendeverance/ToRc/releases`;
}

// The Updates group for Settings: the switch, Check now, what the check found, and Install when there is something
// newer and this copy can update itself.
function updatesGroup() {
  const status = el('span', '', updateText(S.update));
  const notes = el('div', 'row explain');
  notes.hidden = true;
  const install = confirmButton('btn', 'Install', 'Unload the model and install?', () => installUpdate(status, show));
  const restart = el('button', 'btn', 'Restart ToRc');
  restart.onclick = async () => {
    if (S.busy) return toast(WAIT_FOR_REPLY);
    // the question stands over the message box, behind this sheet
    if (S.unsaved) closeSheet();
    if (!(await mayLeave('Restart ToRc'))) return;
    const r = await window.torc.updateRestart();
    if (r && !r.ok) toast(`ToRc could not start again: ${r.error}`);
  };
  const both = el('div', 'row-actions');
  both.append(install, restart);
  const installRow = row('Install it', 'Your chats, models, primers, tools and settings stay as they are', both);
  const show = (r) => {
    status.textContent = updateText(r);
    const offer = !!(r && r.ok && r.newer);
    const done = !!(r && r.installed);
    install.hidden = done;
    restart.hidden = !done;
    installRow[0].hidden = !(done || (offer && r.portable && r.zip));
    notes.hidden = !offer;
    if (offer) {
      notes.replaceChildren(el('b', '', `What is new in ${r.latest}. `), document.createTextNode(r.notes || ''));
    }
  };
  const now = el('button', 'btn', 'Check now');
  now.disabled = !S.settings.updateCheck;
  now.onclick = async () => {
    status.textContent = 'Asking GitHub…';
    show(await checkUpdate());
  };
  const on = toggle(S.settings.updateCheck, async (v) => {
    await setSettings({ updateCheck: v, updateAsked: true });
    now.disabled = !v;
    if (!v) S.update = null;
    show(S.update);
  });
  show(S.update);
  const newest = row('Newest version', '', now);
  newest[0].querySelector('.lb').append(status);
  return group('Updates', [
    row('Check for new versions', 'Asks GitHub each time ToRc starts', on, UPDATE_WHY),
    newest,
    [notes],
    installRow,
  ]);
}

async function installUpdate(status, show) {
  if (S.busy) return toast(WAIT_FOR_REPLY);
  if (S.job) return toast(WAIT_FOR_JOB);
  if (S.loading) return toast(WAIT_FOR_LOAD);
  // a job, as far as the page goes: no load, reply or second install until it ends
  S.job = true;
  status.textContent = 'Downloading…';
  S.onJobLine = (line) => {
    status.textContent = line.trim();
  };
  const r = await window.torc.updateInstall();
  S.onJobLine = null;
  S.job = false;
  if (r.ok) S.update = { ...S.update, ok: true, installed: r.version };
  // the engine is stopped just before the files change places
  if (r.stopped) Object.assign(S, { loaded: null, vision: false, asWorker: false, notices: [] });
  render();
  show(S.update);
  if (!r.ok) status.textContent = r.error || 'The update failed; nothing was changed';
}

// At start: the question, once; then, if checks are on, a look at GitHub and a note when something is newer.
async function updateOnStart() {
  window.torc.updateTidy();
  if (!S.settings.updateAsked) {
    setTimeout(askUpdateOnce, 1500);
    return;
  }
  if (!S.settings.updateCheck) return;
  const r = await checkUpdate();
  if (r.ok && r.newer) toast(`ToRc ${r.latest} is out. Settings has it under Updates`);
}

function askUpdateOnce() {
  // another sheet (a first run's own) goes first; the question waits for the next start
  if ($('sheet').dataset.name || S.job) return;
  // asked once: closed without an answer is a no, which Settings can change
  setSettings({ updateAsked: true }).catch(() => {});
  const body = sheet('Check for new versions?', 'ToRc can ask GitHub, each time it starts, if a newer version is out.');
  body.append(
    el('p', '', `${UPDATE_SENDS} Nothing is installed unless you choose to.`),
    el('p', 'muted', 'You can change this in Settings, under Updates.'),
  );
  const yes = el('button', 'btn primary', 'Yes, check');
  const no = el('button', 'btn', 'No, don’t check');
  const answer = async (v) => {
    await setSettings({ updateCheck: v, updateAsked: true });
    closeSheet();
    if (v) updateOnStart();
  };
  yes.onclick = () => answer(true);
  no.onclick = () => answer(false);
  const bar = el('div', 'row-actions');
  bar.append(no, yes);
  body.append(bar);
}
