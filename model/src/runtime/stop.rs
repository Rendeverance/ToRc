//! stop.rs - a clean end when the system asks the program to stop: Ctrl+C, Ctrl+Break, the console closed or the user
//! logged off (Windows), SIGINT and SIGTERM (Linux, macOS). torc-server and a two-machine worker use it (install).
//!
//! The reply being written is ended and no other is started (stopping), the connections to the other machine are shut,
//! and the NPU's session is closed, which some of its drivers do not do for a program that is killed. All of that is
//! done on a thread of its own and waited for no longer than a limit, after which the process ends whatever is still
//! open, so a stop never hangs. A second signal ends it at once.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// How long the reply being written may take to end, and the whole stop. Docker sends SIGKILL after 10 seconds.
const LIMITS: (Duration, Duration) = (Duration::from_secs(5), Duration::from_secs(8));
/// The same when the console closes or the user logs off: Windows ends the process after 5 seconds.
#[cfg(windows)]
const SHORT: (Duration, Duration) = (Duration::from_secs(2), Duration::from_secs(4));

static STOP: AtomicBool = AtomicBool::new(false);

/// Whether nothing is being worked on (install).
type Idle = Box<dyn Fn() -> bool + Send + Sync>;
static IDLE: OnceLock<Idle> = OnceLock::new();

/// Whether the program is stopping: nothing new is to be started, and a reply being written ends.
pub fn stopping() -> bool {
    STOP.load(Ordering::Relaxed)
}

/// Has the system's stop signals end the program cleanly. `idle`: whether nothing is being worked on, which a stop
/// waits for a moment. Called once, before the model loads.
pub fn install(idle: impl Fn() -> bool + Send + Sync + 'static) {
    if IDLE.set(Box::new(idle)).is_ok() {
        listen();
    }
}

/// Closes what is open and ends the process: with 0, or 1 when it could not all be closed in time. This thread prints
/// nothing and takes no lock, as either could wait for ever.
fn stop((reply, all): (Duration, Duration)) -> ! {
    if STOP.swap(true, Ordering::SeqCst) {
        end(1);
    }
    let t0 = Instant::now();
    let (tx, rx) = std::sync::mpsc::channel();
    // (a broken stderr must not keep anything from being closed: eprintln would panic)
    let say = |s: &str| drop(std::io::Write::write_all(&mut std::io::stderr(), s.as_bytes()));
    let closing = move || {
        say("stopping: closing the connections and the NPU\n");
        while !IDLE.get().is_none_or(|idle| idle()) && t0.elapsed() < reply {
            std::thread::sleep(Duration::from_millis(20));
        }
        crate::pipe::close_all();
        crate::npu::close();
        say("stopped\n");
        let _ = tx.send(());
    };
    let started = std::thread::Builder::new().name("stop".into()).spawn(closing).is_ok();
    if started && rx.recv_timeout(all.saturating_sub(t0.elapsed())).is_ok() {
        end(0);
    }
    let late = move || say("stopping: not everything could be closed in time; ending now\n");
    let _ = std::thread::Builder::new().spawn(late);
    std::thread::sleep(Duration::from_millis(100));
    end(1)
}

/// Ends the process at once, without the exit handlers: a driver's own could wait for ever.
#[cfg(windows)]
fn end(code: i32) -> ! {
    #[allow(non_snake_case)]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn TerminateProcess(process: *mut std::ffi::c_void, code: u32) -> i32;
    }
    // SAFETY: this process's own pseudo handle
    unsafe { TerminateProcess(GetCurrentProcess(), code as u32) };
    // not reached: a process may always end itself
    std::process::abort()
}

#[cfg(not(windows))]
fn end(code: i32) -> ! {
    unsafe extern "C" {
        fn _exit(code: i32) -> !;
    }
    // SAFETY: ends the process
    unsafe { _exit(code) }
}

#[cfg(windows)]
fn listen() {
    #[allow(non_snake_case)]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(f: unsafe extern "system" fn(u32) -> i32, add: i32) -> i32;
    }
    // Windows calls it on a thread of its own, one call at a time. Ctrl+C and Ctrl+Break (0 and 1) return, so that a
    // second one is heard. A closed console, a logoff and a shutdown (2, 5 and 6) do not: Windows ends the process as
    // soon as they do
    unsafe extern "system" fn asked(event: u32) -> i32 {
        if event > 1 {
            stop(SHORT);
        }
        if stopping() || std::thread::Builder::new().name("signals".into()).spawn(|| stop(LIMITS)).is_err() {
            end(1);
        }
        1
    }
    // SAFETY: the handler is a function of this program, which stays loaded
    unsafe { SetConsoleCtrlHandler(asked, 1) };
}

#[cfg(unix)]
fn listen() {
    use std::io::Read;
    use std::os::fd::IntoRawFd;
    use std::sync::atomic::AtomicI32;
    static BELL: AtomicI32 = AtomicI32::new(-1);
    static ASKED: AtomicBool = AtomicBool::new(false);
    type Handler = extern "C" fn(i32);
    unsafe extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn write(fd: i32, buf: *const std::ffi::c_void, n: usize) -> isize;
    }
    // only what a signal handler may do: two atomics and a write. The rest happens on the thread below
    extern "C" fn asked(sig: i32) {
        if ASKED.swap(true, Ordering::SeqCst) {
            end(128 + sig);
        }
        // SAFETY: one byte, into the socket below, which is never closed
        unsafe { write(BELL.load(Ordering::SeqCst), [0u8].as_ptr().cast(), 1) };
    }
    let Ok((mut heard, bell)) = std::os::unix::net::UnixStream::pair() else { return };
    let wait = move || {
        if heard.read_exact(&mut [0u8]).is_ok() {
            stop(LIMITS)
        }
    };
    if std::thread::Builder::new().name("signals".into()).spawn(wait).is_err() {
        return;
    }
    BELL.store(bell.into_raw_fd(), Ordering::SeqCst);
    const SIG_IGN: usize = 1;
    // SIGINT and SIGTERM, on Linux and macOS alike
    for sig in [2, 15] {
        // SAFETY: a handler that only does what it may. A signal the program was started to ignore (nohup, a script's
        // background job) stays ignored
        unsafe {
            if signal(sig, asked as Handler as usize) == SIG_IGN {
                signal(sig, SIG_IGN);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read};
    use std::net::{TcpListener, TcpStream};
    use std::process::{Child, Command, Stdio};

    const CASE: &str = "STOP_TEST_CASE";
    /// The address of the other machine, for the program to be stopped.
    const PEER: &str = "STOP_TEST_PEER";

    /// Not a test by itself: the program the test below stops, in a process of its own.
    #[test]
    fn a_program_to_stop() {
        let Ok(case) = std::env::var(CASE) else { return };
        // "idle": nothing to wait for. "busy": a reply that ends when told to. "stuck": something never comes back
        let _link = crate::pipe::Conn::new(TcpStream::connect(std::env::var(PEER).unwrap()).unwrap());
        let t0 = Instant::now();
        install(move || match case.as_str() {
            "idle" => true,
            "busy" => stopping() && t0.elapsed() > Duration::from_millis(1500),
            _ => loop {
                std::thread::park();
            },
        });
        eprintln!("ready");
        std::thread::sleep(Duration::from_secs(60));
    }

    /// Sends what Ctrl+Break or `kill` does. False where this session has no console to send it through.
    fn ask(c: &Child) -> bool {
        #[cfg(windows)]
        {
            #[allow(non_snake_case)]
            unsafe extern "system" {
                fn GenerateConsoleCtrlEvent(event: u32, group: u32) -> i32;
            }
            // SAFETY: Ctrl+Break to the process group the child was started as
            unsafe { GenerateConsoleCtrlEvent(1, c.id()) != 0 }
        }
        #[cfg(unix)]
        Command::new("kill").args(["-TERM", &c.id().to_string()]).status().is_ok_and(|s| s.success())
    }

    fn start(case: &str) -> (Child, TcpStream) {
        let peer = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "runtime::stop::tests::a_program_to_stop", "--nocapture"]);
        cmd.env(CASE, case).env(PEER, peer.local_addr().unwrap().to_string());
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut cmd, 0x200); // CREATE_NEW_PROCESS_GROUP
        let mut c = cmd.stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
        // what it prints is read to its end by a thread, so that it never waits for a reader
        let mut lines = BufReader::new(c.stderr.take().unwrap()).lines().map_while(std::result::Result::ok);
        assert!(lines.any(|l| l == "ready"), "{case}: did not start");
        std::thread::spawn(move || lines.for_each(drop));
        (c, peer.accept().unwrap().0)
    }

    #[test]
    fn a_stop_ends_the_program_and_never_hangs() {
        // the case, whether it is asked twice, its exit code, and the seconds it may take
        let cases = [
            ("idle", false, 0, 0.0..4.0),
            ("busy", false, 0, 0.2..5.0),
            ("stuck", false, 1, 7.0..12.0),
            ("stuck", true, 1, 0.0..4.0),
        ];
        std::thread::scope(|s| {
            for (case, twice, code, secs) in cases {
                s.spawn(move || {
                    let (mut c, mut link) = start(case);
                    let t0 = Instant::now();
                    if !ask(&c) {
                        eprintln!("skipped: no console here to send Ctrl+Break through");
                        let _ = c.kill();
                        return;
                    }
                    if twice {
                        std::thread::sleep(Duration::from_millis(500));
                        ask(&c);
                    }
                    let got = loop {
                        if let Some(r) = c.try_wait().unwrap() {
                            break r;
                        }
                        if t0.elapsed() > Duration::from_secs(20) {
                            let _ = c.kill();
                            panic!("{case}: still running after 20 s");
                        }
                        std::thread::sleep(Duration::from_millis(20));
                    };
                    let took = t0.elapsed().as_secs_f64();
                    // (the second SIGTERM's own code, as a shell gives it)
                    let ended = got.code() == Some(code) || cfg!(unix) && twice && got.code() == Some(143);
                    assert!(ended, "{case} twice {twice}: {got:?} after {took:.1} s");
                    assert!(secs.contains(&took), "{case} twice {twice}: {took:.1} s");
                    // the other machine sees the connection end, not break
                    if code == 0 {
                        assert_eq!(link.read(&mut [0u8]).expect("closed"), 0, "{case}");
                    }
                });
            }
        });
    }
}
