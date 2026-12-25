//! update.rs - the app's own update check. Nothing here runs until the user turns it on in Settings ("updateCheck");
//! off, the app never touches the network for it. On, it asks GitHub's API for ToRc's latest release and compares it
//! with this build's version. On the user's word it fetches this system's zip, checks it against the release's
//! SHA256SUMS and puts the new program files in place of the old ones in this portable folder: the app, engine/, the
//! documents and the licences. The user's folders (chats, data, models, primers, mcps, tools, workspace) are not
//! touched, and the settings and tunes outside the folder neither. The hash catches a damaged download; it does not
//! prove who made the release, which rests on the GitHub account.
//!
//! Windows lets a running program be renamed but not overwritten, so every file about to be replaced is first renamed
//! to `<name>.torc-old`. What the swap is about to do is written down first (JOURNAL), and the app itself is swapped
//! last: an update that is cut short is undone at the next start (recover) by an app that is still the old one. The
//! old files go once the new version has shown its page (tidy). One update at a time, over every ToRc running from
//! this folder (LOCK).

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, Instant};

const LATEST: &str = "https://api.github.com/repos/Rendeverance/ToRc/releases/latest";
/// Where a release's files live; nothing is fetched from anywhere else
const FILES: &str = "https://github.com/Rendeverance/ToRc/releases/download/";
/// The portable folder's own folders, which hold the user's things: an update never writes into them
const USER_DIRS: [&str; 7] = ["chats", "data", "models", "primers", "mcps", "tools", "workspace"];
const OLD: &str = ".torc-old";
/// The swap's journal, in the portable folder: one line a file, "+" for a new one and "=" for one that replaces another
const JOURNAL: &str = ".torc-update.journal";
const LOCK: &str = ".torc-update.lock";
/// The engine's programs a release must hold (desktop/package/pack.sh)
const ENGINE: [&str; 5] = ["torc-server", "torc-run", "torc-tune", "torc", "hwscan"];

/// The version this run of the app has put in place: from then on the folder is that version, and this run is old.
static INSTALLED: Mutex<Option<String>> = Mutex::new(None);

/// This system's name in the release's zips (desktop/package/pack.sh): windows-x64, windows-arm64, linux-x64,
/// linux-arm64, macos-arm64.
pub fn platform() -> String {
    let os = if cfg!(windows) {
        "windows"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        "linux"
    };
    let arch = if cfg!(target_arch = "aarch64") { "arm64" } else { "x64" };
    format!("{os}-{arch}")
}

/// "v0.1.17" or "0.1.17" as its numbers; None for anything else, so a tag such as 0.2.0-beta is never offered.
fn numbers(v: &str) -> Option<Vec<u64>> {
    let n: Option<Vec<u64>> = v.trim().trim_start_matches('v').split('.').map(|p| p.parse().ok()).collect();
    n.filter(|n| !n.is_empty())
}

/// Whether version `a` is later than `b`, number by number (0.1.10 after 0.1.9).
pub fn newer(a: &str, b: &str) -> bool {
    match (numbers(a), numbers(b)) {
        (Some(a), Some(b)) => a > b,
        _ => false,
    }
}

fn get(url: &str, api: bool, limit: u64) -> Result<Vec<u8>, String> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(60))
        .build();
    let mut rq = agent.get(url).set("User-Agent", concat!("torc-desktop/", env!("CARGO_PKG_VERSION")));
    if api {
        rq = rq.set("Accept", "application/vnd.github+json");
    }
    let res = rq.call().map_err(|e| e.to_string())?;
    let mut b = Vec::new();
    res.into_reader().take(limit).read_to_end(&mut b).map_err(|e| e.to_string())?;
    Ok(b)
}

/// The latest release against this build: {ok, current, latest, newer, notes, page, zip, sums, size, portable,
/// installed}. `installed` is the version already put in place, waiting for a restart.
pub fn check() -> Value {
    let current = env!("CARGO_PKG_VERSION");
    let answer =
        get(LATEST, true, 4 << 20).and_then(|b| serde_json::from_slice::<Value>(&b).map_err(|e| e.to_string()));
    let j = match answer {
        Ok(j) => j,
        Err(e) => return json!({"ok": false, "error": format!("GitHub did not answer: {e}")}),
    };
    let latest = j["tag_name"].as_str().unwrap_or("").trim_start_matches('v').to_string();
    if numbers(&latest).is_none() {
        return json!({"ok": false, "error": "the latest release has no version number"});
    }
    let zip = format!("ToRc-{latest}-{}.zip", platform());
    let asset = |name: &str| j["assets"].as_array().and_then(|a| a.iter().find(|x| x["name"] == name)).cloned();
    let (z, sums) = (asset(&zip), asset("SHA256SUMS"));
    json!({
        "ok": true, "current": current, "latest": latest, "newer": newer(&latest, current),
        "notes": j["body"], "page": j["html_url"],
        "zip": z.as_ref().map(|a| a["browser_download_url"].clone()), "size": z.as_ref().map(|a| a["size"].clone()),
        "sums": sums.map(|a| a["browser_download_url"].clone()),
        "portable": crate::portable_root().is_some(),
        "installed": *INSTALLED.lock().unwrap(),
    })
}

/// Fetches the latest release, checks it, and swaps its program files in. It asks GitHub itself instead of taking an
/// address from the window, so nothing shown in the window can choose what gets installed. `stop` ends the engine; it
/// is called once everything else is ready. `say` reports each step.
pub fn install(say: &dyn Fn(&str), stop: &dyn Fn()) -> Value {
    if let Some(v) = INSTALLED.lock().unwrap().as_ref() {
        return json!({"ok": true, "version": v});
    }
    let Some(root) = crate::portable_root() else {
        return json!({"ok": false, "error": "ToRc is not running from its own folder, so it cannot update itself"});
    };
    let lock = match hold(&root) {
        Ok(l) => l,
        Err(e) => return json!({"ok": false, "error": e}),
    };
    // an earlier update that could not be put back holds the only copy of some files: that comes first
    if let Some(Err(e)) = undo(&root) {
        return json!({"ok": false, "error": format!("an earlier update is still half done, and {e}{}", by_hand(&root))});
    }
    let c = check();
    if c["ok"] != true {
        return c;
    }
    if c["newer"] != true {
        return json!({"ok": false, "error": "this is already the latest version"});
    }
    let done = install_inner(&root, &c, say, stop);
    drop(lock);
    match done {
        Ok(v) => {
            *INSTALLED.lock().unwrap() = Some(v.clone());
            json!({"ok": true, "version": v})
        }
        Err(e) => json!({"ok": false, "error": e}),
    }
}

/// This folder's update lock, held until the file is dropped. The system lets it go when the process ends.
fn hold(root: &Path) -> Result<std::fs::File, String> {
    let f = std::fs::File::create(root.join(LOCK)).map_err(|e| format!("this folder cannot be written to: {e}"))?;
    match f.try_lock() {
        Ok(()) => Ok(f),
        Err(std::fs::TryLockError::WouldBlock) => Err("another ToRc is updating this folder".into()),
        // a file system without locks (some network drives): there is nothing to wait for
        Err(std::fs::TryLockError::Error(e)) if e.kind() == std::io::ErrorKind::Unsupported => Ok(f),
        Err(std::fs::TryLockError::Error(e)) => Err(format!("this folder cannot be locked for the update: {e}")),
    }
}

fn install_inner(root: &Path, c: &Value, say: &dyn Fn(&str), stop: &dyn Fn()) -> Result<String, String> {
    let ver = c["latest"].as_str().filter(|v| numbers(v).is_some()).ok_or("no version to install")?;
    let Some(zip_url) = c["zip"].as_str() else {
        return Err("the release has no zip for this system".into());
    };
    let Some(sums_url) = c["sums"].as_str() else {
        return Err("the release has no SHA256SUMS to check its zip against".into());
    };
    if !(ours(zip_url) && ours(sums_url)) {
        return Err("the release's files are not in ToRc's own repository; nothing was changed".into());
    }
    let name = format!("ToRc-{ver}-{}", platform());
    let sums = String::from_utf8(get(sums_url, false, 1 << 20)?).map_err(|e| e.to_string())?;
    let want = listed(&sums, &format!("{name}.zip")).ok_or("SHA256SUMS lists no zip for this system")?;
    say(&format!("Downloading {name}.zip"));
    let bytes = get(zip_url, false, 1 << 30)?;
    if format!("{:x}", Sha256::digest(&bytes)) != want {
        return Err("the download does not match the release's SHA256SUMS; nothing was changed".into());
    }
    say(&format!("{} MB, hash checked. Unpacking", bytes.len() >> 20));
    // a folder of this run's own, on the same disk, so the files move by renaming
    let dir = root.join(format!(".torc-update-{}", std::process::id()));
    std::fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let r = unpack_and_swap(root, &dir, &name, &bytes, say, stop);
    let _ = std::fs::remove_dir_all(&dir);
    r.map(|()| ver.to_string())
}

fn unpack_and_swap(
    root: &Path,
    dir: &Path,
    name: &str,
    bytes: &[u8],
    say: &dyn Fn(&str),
    stop: &dyn Fn(),
) -> Result<(), String> {
    let archive = dir.join(format!("{name}.zip"));
    std::fs::write(&archive, bytes).map_err(|e| format!("the download could not be written: {e}"))?;
    unzip(&archive, dir)?;
    let new = dir.join(name);
    let app = format!("ToRc{}", crate::EXE);
    let programs = ENGINE.iter().map(|e| format!("engine/{e}{}", crate::EXE)).chain([app.clone()]);
    for p in programs {
        if !std::fs::metadata(new.join(&p)).is_ok_and(|m| m.is_file() && m.len() > 0) {
            return Err(format!(
                "{p} is missing after unpacking (a full disk, or a virus scanner); nothing was changed"
            ));
        }
    }
    // on the disk before the first old file moves: a power cut later must not leave a name without its contents
    for f in program_files(&new) {
        let p = new.join(&f);
        patient(|| std::fs::File::options().write(true).open(&p)?.sync_all())
            .map_err(|e| format!("{}: {e}; nothing was changed", f.display()))?;
    }
    say("Putting the new program files in place");
    stop();
    swap(&new, root, &app)
}

/// Whether a file's address is one of ToRc's own releases
fn ours(url: &str) -> bool {
    url.starts_with(FILES)
}

/// The hash SHA256SUMS gives for `file` (lines of "<hash>  <file>").
fn listed(sums: &str, file: &str) -> Option<String> {
    sums.lines()
        .filter_map(|l| l.split_once("  "))
        .find(|(_, f)| f.trim().trim_start_matches('*') == file)
        .map(|(h, _)| h.trim().to_lowercase())
}

/// The system's own unpacker: Windows' tar (which reads zips, and takes a path as it is: Expand-Archive reads [ ] in
/// one as a pattern), ditto on a Mac, unzip on Linux.
fn unzip(archive: &Path, to: &Path) -> Result<(), String> {
    #[cfg(windows)]
    let st = {
        let system = std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from("C:\\Windows"), PathBuf::from);
        let tar = system.join("System32").join("tar.exe");
        // by its name, from inside its own folder: tar may not take a path with letters outside its code page
        let name = archive.file_name().unwrap_or_default();
        crate::jobs::quiet(Command::new(tar).arg("-xf").arg(name).current_dir(to)).status()
    };
    #[cfg(target_os = "macos")]
    let st = Command::new("ditto").arg("-x").arg("-k").arg(archive).arg(to).status();
    #[cfg(all(unix, not(target_os = "macos")))]
    let st = Command::new("unzip").arg("-q").arg(archive).arg("-d").arg(to).status();
    match st {
        Ok(s) if s.success() => Ok(()),
        Ok(_) => Err("the zip would not unpack; nothing was changed".into()),
        Err(e) => Err(format!("no unpacker on this system ({e}); nothing was changed")),
    }
}

/// The program files under `new`, as paths relative to it: everything outside the user's folders.
fn program_files(new: &Path) -> Vec<PathBuf> {
    fn walk(base: &Path, d: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(d) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let rel = p.strip_prefix(base).unwrap_or(&p).to_path_buf();
            let top = rel.components().next().map(|c| c.as_os_str().to_string_lossy().to_string());
            if top.as_deref().is_some_and(|t| USER_DIRS.contains(&t)) {
                continue;
            }
            // not through a link, which can lead anywhere
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                walk(base, &p, out);
            } else {
                out.push(rel);
            }
        }
    }
    let mut out = Vec::new();
    walk(new, new, &mut out);
    out
}

fn old_of(p: &Path) -> PathBuf {
    let mut s = p.as_os_str().to_os_string();
    s.push(OLD);
    PathBuf::from(s)
}

/// A step on a file, tried again for a few seconds: a virus scanner often holds a new file for a moment. Windows then
/// says access denied, a sharing violation (32) or a lock violation (33).
fn patient<T>(step: impl Fn() -> std::io::Result<T>) -> std::io::Result<T> {
    let held = |e: &std::io::Error| {
        e.kind() == std::io::ErrorKind::PermissionDenied || cfg!(windows) && matches!(e.raw_os_error(), Some(32 | 33))
    };
    let t0 = Instant::now();
    loop {
        match step() {
            Err(e) if held(&e) && t0.elapsed() < Duration::from_secs(4) => {
                std::thread::sleep(Duration::from_millis(200));
            }
            r => return r,
        }
    }
}

fn rename(from: &Path, to: &Path) -> std::io::Result<()> {
    patient(|| std::fs::rename(from, to))
}

/// What to do by hand when the app's own file is the one that is missing: starting it again cannot help then.
fn by_hand(root: &Path) -> String {
    let app = format!("ToRc{}", crate::EXE);
    if root.join(&app).exists() || !old_of(&root.join(&app)).exists() {
        return String::new();
    }
    format!(". Before you close this window, rename {app}{OLD} back to {app} in ToRc's folder")
}

/// Puts one swapped file back as it was: the new one away, and the old one, if there was one, under its own name. A
/// new file that is in use cannot be deleted on Windows, only renamed; tidy removes it later.
fn put_back(dst: &Path, replaced: bool) -> std::io::Result<()> {
    let old = old_of(dst);
    if replaced && !old.exists() {
        return Ok(()); // not renamed aside yet, so this is still the old file
    }
    if dst.exists() && patient(|| std::fs::remove_file(dst)).is_err() {
        let mut away = dst.as_os_str().to_os_string();
        away.push(format!(".cut{OLD}"));
        rename(dst, Path::new(&away))?;
    }
    if replaced { rename(&old, dst) } else { Ok(()) }
}

/// Each program file of `new` to the same place under `root`, the file it replaces renamed to `<name>.torc-old` first
/// and `app` last of all. The journal says beforehand what will be done. If a step fails, everything done so far is
/// put back; if even that fails the journal stays, and the next start tries again.
fn swap(new: &Path, root: &Path, app: &str) -> Result<(), String> {
    let mut files = program_files(new);
    files.sort_by_key(|f| (f.as_os_str() == app, f.clone()));
    // last time's leftovers go first, so that a .torc-old always belongs to this swap; one that is the only copy of
    // its file goes back to its own name instead
    for f in &files {
        let dst = root.join(f);
        let old = old_of(&dst);
        if old.exists() {
            let r = if dst.exists() { patient(|| std::fs::remove_file(&old)) } else { rename(&old, &dst) };
            r.map_err(|e| format!("{}: {e}; restart ToRc and try again", old.display()))?;
        }
    }
    let plan: Vec<(PathBuf, bool)> = files.into_iter().map(|f| (f.clone(), root.join(&f).exists())).collect();
    let text: String =
        plan.iter().map(|(f, had)| format!("{}{}\n", if *had { '=' } else { '+' }, f.to_string_lossy())).collect();
    // written under another name first, so that a journal is always whole
    let journal = root.join(JOURNAL);
    let draft = root.join(format!("{JOURNAL}.new"));
    let write = || -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::fs::File::create(&draft)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        drop(f);
        rename(&draft, &journal)
    };
    if let Err(e) = write() {
        let _ = std::fs::remove_file(&draft);
        return Err(format!("{}: {e}; nothing was changed", journal.display()));
    }
    for (rel, had) in &plan {
        let dst = root.join(rel);
        let step = (|| -> std::io::Result<()> {
            if *had {
                rename(&dst, &old_of(&dst))?;
            }
            if let Some(d) = dst.parent() {
                std::fs::create_dir_all(d)?;
            }
            rename(&new.join(rel), &dst)
        })();
        if let Err(e) = step {
            let why = format!("{}: {e}", rel.display());
            return Err(match roll_back(root) {
                Ok(()) => format!("{why}; the old version is back in place"),
                Err(b) => match by_hand(root) {
                    h if h.is_empty() => {
                        format!("{why}; and {b}. Close every ToRc and start it again: it will put the old version back")
                    }
                    h => format!("{why}; and {b}{h}, then start it again: it will put the rest back"),
                },
            });
        }
    }
    // the new version is whole from here on; a journal that cannot be removed now goes at the next start (undo)
    let _ = patient(|| std::fs::remove_file(&journal));
    Ok(())
}

/// Undoes what the journal lists, newest first, and removes the journal once all of it is undone.
fn roll_back(root: &Path) -> Result<(), String> {
    let journal = root.join(JOURNAL);
    let text = std::fs::read_to_string(&journal).map_err(|e| format!("{}: {e}", journal.display()))?;
    let mut failed = Vec::new();
    for l in text.lines().rev() {
        let (Some(kind), rel) = (l.chars().next(), l.get(1..).unwrap_or("")) else { continue };
        let safe = Path::new(rel).components().all(|c| matches!(c, std::path::Component::Normal(_)));
        if rel.is_empty() || !safe {
            continue;
        }
        if let Err(e) = put_back(&root.join(rel), kind == '=') {
            failed.push(format!("{rel} could not be put back ({e})"));
        }
    }
    if !failed.is_empty() {
        return Err(failed.join(", "));
    }
    patient(|| std::fs::remove_file(&journal)).map_err(|e| format!("{}: {e}", journal.display()))
}

/// At start, before anything else uses the folder: an update that was cut short is undone. None: there was nothing to
/// undo; an error is for the user, whose folder still holds parts of two versions.
pub fn recover() -> Option<Result<(), String>> {
    recover_in(&crate::portable_root()?)
}

fn recover_in(root: &Path) -> Option<Result<(), String>> {
    if !root.join(JOURNAL).exists() {
        return None;
    }
    let _lock = hold(root).ok()?; // another ToRc is in the middle of it
    undo(root)
}

/// Undoes what a journal left in this folder lists; the caller holds the lock.
fn undo(root: &Path) -> Option<Result<(), String>> {
    let journal = root.join(JOURNAL);
    let text = match patient(|| std::fs::read_to_string(&journal)) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => return Some(Err(format!("{} cannot be read: {e}", journal.display()))),
    };
    // every new file in its place, with the old one beside it: only the journal was left to remove. An empty one lists
    // nothing
    let done = |l: &str| {
        let f = root.join(l.get(1..).unwrap_or(""));
        f.exists() && (!l.starts_with('=') || old_of(&f).exists())
    };
    // the app, which goes last, the same as its old copy: someone copied it back by hand, and the rest is still new
    let copied = text.lines().last().and_then(|l| l.strip_prefix('=')).is_some_and(|l| {
        let f = root.join(l);
        std::fs::read(&f).ok().is_some_and(|a| std::fs::read(old_of(&f)).is_ok_and(|b| a == b))
    });
    if text.lines().all(done) && !copied {
        let _ = patient(|| std::fs::remove_file(&journal));
        return None;
    }
    Some(roll_back(root))
}

/// Once the page is up: removes the `.torc-old` files the last update left (the old app could not be removed while it
/// ran), and an update's own folder. Never the only copy of a file, and nothing while an update runs or waits to be
/// undone.
pub fn tidy() {
    if let Some(root) = crate::portable_root() {
        tidy_in(&root);
    }
}

fn tidy_in(root: &Path) {
    if INSTALLED.lock().unwrap().is_some() || root.join(JOURNAL).exists() || !root.join(LOCK).exists() {
        return;
    }
    let Ok(_lock) = hold(root) else { return };
    for d in [root.to_path_buf(), root.join("engine"), root.join("docs")] {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if let Some(n) = name.strip_suffix(OLD)
                && (d.join(n).exists() || n.ends_with(".cut"))
            {
                let _ = std::fs::remove_file(e.path());
            }
            if name.starts_with(".torc-update-") && e.file_type().is_ok_and(|t| t.is_dir()) {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
    }
}

/// Starts the app in this folder again (the new version after an update) and reports whether it started; the caller
/// then closes this one.
pub fn restart() -> Value {
    let Some(root) = crate::portable_root() else { return json!({"ok": false, "error": "not a portable folder"}) };
    match Command::new(root.join(format!("ToRc{}", crate::EXE))).current_dir(&root).spawn() {
        Ok(_) => json!({"ok": true}),
        Err(e) => json!({"ok": false, "error": e.to_string()}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare_number_by_number() {
        assert!(newer("0.1.17", "0.1.16"));
        assert!(newer("v0.1.10", "0.1.9"));
        assert!(newer("0.2.0", "0.1.99"));
        assert!(!newer("0.1.16", "0.1.16"));
        assert!(!newer("0.1.15", "0.1.16"));
        assert!(!newer("0.2.0-beta", "0.1.16"));
        assert!(!newer("", "0.1.16"));
    }

    #[test]
    fn the_zip_name_matches_pack_sh() {
        let known = ["windows-x64", "windows-arm64", "linux-x64", "linux-arm64", "macos-arm64", "macos-x64"];
        assert!(known.contains(&platform().as_str()));
    }

    #[test]
    fn sha256sums_lines_are_read() {
        let s = "abc123  ToRc-0.1.17-windows-x64.zip\nDEF456 *ToRc-0.1.17-linux-x64.zip\n";
        assert_eq!(listed(s, "ToRc-0.1.17-windows-x64.zip").as_deref(), Some("abc123"));
        assert_eq!(listed(s, "ToRc-0.1.17-macos-arm64.zip"), None);
    }

    #[test]
    fn user_folders_are_never_program_files() {
        let d = std::env::temp_dir().join(format!("torc-upd-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let files =
            ["ToRc.exe", "engine/torc-server.exe", "docs/GUIDE.md", "data/keep.txt", "models/a.torc", "chats/c.json"];
        for f in files {
            let p = d.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, b"x").unwrap();
        }
        let mut got: Vec<String> = program_files(&d).iter().map(|p| p.to_string_lossy().replace('\\', "/")).collect();
        got.sort();
        assert_eq!(got, ["ToRc.exe", "docs/GUIDE.md", "engine/torc-server.exe"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// new and root folders holding the app, an engine file and, in root, a model; `extra` is only in the new one
    fn folders(name: &str) -> (PathBuf, PathBuf, PathBuf) {
        let base = std::env::temp_dir().join(format!("torc-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (new, root) = (base.join("new"), base.join("root"));
        for (dir, text) in [(&new, "new"), (&root, "old")] {
            for f in ["ToRc.exe", "engine/torc-server.exe"] {
                let p = dir.join(f);
                std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                std::fs::write(&p, text).unwrap();
            }
        }
        std::fs::write(new.join("engine/extra.dll"), "new").unwrap();
        std::fs::create_dir_all(root.join("models")).unwrap();
        std::fs::write(root.join("models/m.torc"), "model").unwrap();
        std::fs::create_dir_all(root.join("workspace/update")).unwrap();
        std::fs::write(root.join("workspace/update/mine.txt"), "mine").unwrap();
        (base, new, root)
    }

    fn text(p: &Path) -> String {
        std::fs::read_to_string(p).unwrap_or_default()
    }

    #[test]
    fn a_swap_keeps_the_old_files_until_the_new_version_runs() {
        let (base, new, root) = folders("swap");
        swap(&new, &root, "ToRc.exe").unwrap();
        for f in ["ToRc.exe", "engine/torc-server.exe"] {
            assert_eq!(text(&root.join(f)), "new");
            assert_eq!(text(&old_of(&root.join(f))), "old");
        }
        assert!(!root.join(JOURNAL).exists());
        // the only copy of a file is never tidied away, nor anything of the user's
        std::fs::write(root.join("engine/lost.exe.torc-old"), "old").unwrap();
        std::fs::write(root.join("models/mine.torc-old"), "model").unwrap();
        drop(hold(&root).unwrap());
        tidy_in(&root);
        assert!(!root.join("ToRc.exe.torc-old").exists() && !root.join("engine/torc-server.exe.torc-old").exists());
        assert!(root.join("engine/lost.exe.torc-old").exists() && root.join("models/mine.torc-old").exists());
        assert_eq!(text(&root.join("models/m.torc")), "model");
        assert_eq!(text(&root.join("workspace/update/mine.txt")), "mine");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_failed_swap_puts_the_old_files_back() {
        let (base, new, root) = folders("swapback");
        // a file where the new version has a folder: that step fails
        std::fs::create_dir_all(new.join("zz")).unwrap();
        std::fs::write(new.join("zz/x.exe"), "new").unwrap();
        std::fs::write(root.join("zz"), "a file").unwrap();
        let e = swap(&new, &root, "ToRc.exe").unwrap_err();
        assert!(e.contains("back in place"), "{e}");
        for f in ["ToRc.exe", "engine/torc-server.exe"] {
            assert_eq!(text(&root.join(f)), "old");
            assert!(!old_of(&root.join(f)).exists());
        }
        assert!(!root.join("engine/extra.dll").exists() && !root.join(JOURNAL).exists());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn an_update_cut_short_is_undone_at_the_next_start() {
        // the swap's order: engine/extra.dll (new), engine/torc-server.exe, ToRc.exe. Cut after each rename in turn
        for cut in 0..=5 {
            let (base, new, root) = folders(&format!("cut{cut}"));
            std::fs::write(root.join(JOURNAL), "+engine/extra.dll\n=engine/torc-server.exe\n=ToRc.exe\n").unwrap();
            let (srv, app) = (root.join("engine/torc-server.exe"), root.join("ToRc.exe"));
            let moves = [
                (new.join("engine/extra.dll"), root.join("engine/extra.dll")),
                (srv.clone(), old_of(&srv)),
                (new.join("engine/torc-server.exe"), srv.clone()),
                (app.clone(), old_of(&app)),
                (new.join("ToRc.exe"), app.clone()),
            ];
            for (a, b) in &moves[..cut] {
                std::fs::rename(a, b).unwrap();
            }
            let said = recover_in(&root);
            let want = if cut == 5 { "new" } else { "old" };
            assert_eq!((text(&srv), text(&app)), (want.into(), want.into()), "cut after {cut}");
            assert_eq!(said, if cut == 5 { None } else { Some(Ok(())) });
            assert_eq!(root.join("engine/extra.dll").exists(), cut == 5);
            assert!(!root.join(JOURNAL).exists());
            assert!(recover_in(&root).is_none());
            let _ = std::fs::remove_dir_all(&base);
        }
    }

    #[test]
    fn the_only_copy_of_a_file_is_never_deleted() {
        // a swap failed and its roll back too: the engine's only copy is under .torc-old, and the journal is there
        let (base, new, root) = folders("only");
        let srv = root.join("engine/torc-server.exe");
        std::fs::rename(&srv, old_of(&srv)).unwrap();
        std::fs::write(root.join(JOURNAL), "=engine/torc-server.exe\n=ToRc.exe\n").unwrap();
        assert_eq!(undo(&root), Some(Ok(())));
        assert_eq!(text(&srv), "old");
        // the same without its journal: the swap itself puts the file back first, so a failure later still has it
        std::fs::rename(&srv, old_of(&srv)).unwrap();
        std::fs::create_dir_all(new.join("zz")).unwrap();
        std::fs::write(new.join("zz/x.exe"), "new").unwrap();
        std::fs::write(root.join("zz"), "a file").unwrap();
        swap(&new, &root, "ToRc.exe").unwrap_err();
        assert_eq!((text(&srv), text(&root.join("ToRc.exe"))), ("old".into(), "old".into()));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn an_old_app_copied_back_by_hand_is_not_a_finished_update() {
        let (base, new, root) = folders("copied");
        let (srv, app) = (root.join("engine/torc-server.exe"), root.join("ToRc.exe"));
        std::fs::write(root.join(JOURNAL), "=engine/torc-server.exe\n=ToRc.exe\n").unwrap();
        std::fs::rename(&srv, old_of(&srv)).unwrap();
        std::fs::rename(new.join("engine/torc-server.exe"), &srv).unwrap();
        std::fs::rename(&app, old_of(&app)).unwrap();
        std::fs::copy(old_of(&app), &app).unwrap();
        assert_eq!(recover_in(&root), Some(Ok(())));
        assert_eq!((text(&srv), text(&app)), ("old".into(), "old".into()));
        assert!(!old_of(&srv).exists() && !old_of(&app).exists() && !root.join(JOURNAL).exists());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn an_empty_journal_holds_nothing_up() {
        let (base, _, root) = folders("empty");
        std::fs::write(root.join(JOURNAL), "").unwrap();
        assert_eq!(recover_in(&root), None);
        assert!(!root.join(JOURNAL).exists());
        assert_eq!(text(&root.join("ToRc.exe")), "old");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(windows)]
    #[test]
    fn a_file_held_for_a_moment_is_waited_for() {
        use std::os::windows::fs::OpenOptionsExt;
        let (base, new, root) = folders("held");
        // open without sharing, as a scanner does; let go after a second
        let f = std::fs::File::options().read(true).share_mode(0).open(root.join("engine/torc-server.exe")).unwrap();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(1));
            drop(f);
        });
        swap(&new, &root, "ToRc.exe").unwrap();
        t.join().unwrap();
        assert_eq!(text(&root.join("engine/torc-server.exe")), "new");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_journal_cannot_reach_outside_the_folder() {
        let (base, _, root) = folders("journal");
        std::fs::write(base.join("outside.txt"), "mine").unwrap();
        std::fs::write(root.join(JOURNAL), "+../outside.txt\n=ToRc.exe\n").unwrap();
        recover_in(&root);
        assert_eq!(text(&base.join("outside.txt")), "mine");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn one_update_at_a_time() {
        let (base, _, root) = folders("lock");
        let first = hold(&root).unwrap();
        assert!(hold(&root).is_err());
        drop(first);
        assert!(hold(&root).is_ok());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn files_from_elsewhere_are_refused() {
        assert!(ours("https://github.com/Rendeverance/ToRc/releases/download/v0.1.18/SHA256SUMS"));
        assert!(!ours("https://github.com/someone/ToRc/releases/download/v0.1.18/SHA256SUMS"));
        assert!(!ours("http://github.com/Rendeverance/ToRc/releases/download/v0.1.18/SHA256SUMS"));
    }
}
