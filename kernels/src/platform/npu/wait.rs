//! wait.rs - how long the engine waits for the NPU, and what happens when it never answers.
//!
//! ggml's Hexagon backend waits for the DSP in a loop with no end: when a read of the DSP's queue times out it reads
//! again. A DSP that has stopped answering would hold the calling thread, and the lock the NPU tier is used under, for
//! good. So there are two bounds, both TORC_NPU_WAIT_S (seconds, 30 by default; 0 waits for ever):
//!
//! - A graph's end is waited for on a thread of its own ([`Waiter`]), and the engine waits for that thread's answer.
//!   Without one in time the engine carries on and the CPU does the work. The thread stays inside ggml, so what it uses
//!   (the session, the buffers, the graph) is left as it is until the process ends. The same goes for an error that
//!   ggml would end the process for: the thread reports it and never goes back to ggml ([`hand_back`]).
//! - Every other call that can reach the driver runs on the engine's own thread, which nothing can take back from the
//!   driver. Those are [`watched`]: when one does not return, the process ends with a line that says why.
//!
//! The time is counted in steps of a second rather than read off a clock, so a machine that sleeps in the middle of a
//! graph does not wake to a limit that has passed.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{LazyLock, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

/// The seconds a wait lasts unless TORC_NPU_WAIT_S says otherwise. A block's layer is done in well under a second, so
/// this is far past any graph that is still running.
const WAIT_S: u32 = 30;

/// How many times as long a call at load may take (opening the session, a weight buffer, a matrix's copy): those read
/// the model from the drive, which can be a slow one.
pub const LOAD: u32 = 10;

const STEP: Duration = Duration::from_secs(1);

/// The exit code of a process ended by the watch.
const EXIT: i32 = 4;

/// The limit in seconds, or None to wait for ever.
pub fn limit() -> Option<u32> {
    static L: LazyLock<Option<u32>> =
        LazyLock::new(|| Some(crate::switches::num_or_say("TORC_NPU_WAIT_S").unwrap_or(WAIT_S)).filter(|&s| s > 0));
    *L
}

/// Set once the NPU has stopped answering in this process: a new session would go to the same DSP, so none is opened.
static STOPPED: AtomicBool = AtomicBool::new(false);

/// Whether the NPU has stopped answering in this process.
pub fn stopped() -> bool {
    STOPPED.load(Ordering::Relaxed)
}

pub(super) fn set_stopped() {
    STOPPED.store(true, Ordering::Relaxed);
}

/// What came of waiting on a channel.
#[derive(Debug, PartialEq)]
enum Answer<T> {
    Got(T),
    /// the other end is gone
    Gone,
    /// nothing in time
    Silent,
}

/// The next value from `rx`, waiting at most `limit` in steps of `step`.
fn answer<T>(rx: &Receiver<T>, limit: Option<Duration>, step: Duration) -> Answer<T> {
    let Some(mut left) = limit else {
        return rx.recv().map_or(Answer::Gone, Answer::Got);
    };
    loop {
        let part = left.min(step);
        match rx.recv_timeout(part) {
            Ok(v) => return Answer::Got(v),
            Err(RecvTimeoutError::Disconnected) => return Answer::Gone,
            Err(RecvTimeoutError::Timeout) => {
                left -= part;
                if left.is_zero() {
                    return Answer::Silent;
                }
            }
        }
    }
}

/// Why a graph's wait failed.
#[derive(Debug, Clone, PartialEq)]
pub enum Fault {
    /// The call into ggml threw. Its thread is back, so the session can be closed.
    Threw(String),
    /// The waiting thread is still inside ggml, or gone. Nothing it may be using can be freed.
    Lost(String),
}

thread_local! {
    /// On a Waiter's thread: where a failure is reported when ggml is about to end the process (hand_back).
    static REPORT: Cell<Option<Sender<Result<(), Fault>>>> = const { Cell::new(None) };
}

/// Called when ggml is about to end the process, with its message. On a Waiter's thread the failure is handed to the
/// engine and the thread stays here for good, since ggml ends the process as soon as it has it back. On any other
/// thread this returns.
pub(super) fn hand_back(msg: &str) {
    let tx = REPORT.try_with(Cell::take).ok().flatten();
    if tx.is_some_and(|tx| tx.send(Err(Fault::Lost(msg.to_string()))).is_ok()) {
        park();
    }
}

/// Never returns.
pub(super) fn park() -> ! {
    loop {
        std::thread::park();
    }
}

/// The thread that waits for the NPU, so that the engine's own never does: start() has it wait for the graph just
/// queued, and wait() takes its answer.
pub struct Waiter {
    go: Option<Sender<()>>,
    done: Receiver<Result<(), Fault>>,
    thread: Option<std::thread::JoinHandle<()>>,
    limit: Option<Duration>,
    step: Duration,
    lost: bool,
}

impl Waiter {
    /// Starts the thread. It runs `setup` once, then `sync` for each start(): that is the call that returns when the
    /// NPU has finished, or Err with the message of what it threw.
    pub fn new(
        limit: Option<u32>,
        setup: impl FnOnce() + Send + 'static,
        sync: impl FnMut() -> Result<(), String> + Send + 'static,
    ) -> Result<Waiter, String> {
        Waiter::with(limit.map(|s| Duration::from_secs(s.into())), STEP, setup, sync)
    }

    fn with(
        limit: Option<Duration>,
        step: Duration,
        setup: impl FnOnce() + Send + 'static,
        mut sync: impl FnMut() -> Result<(), String> + Send + 'static,
    ) -> Result<Waiter, String> {
        let (go, go_rx) = channel::<()>();
        let (done_tx, done) = channel();
        let thread = std::thread::Builder::new()
            .name("torc-npu".into())
            .spawn(move || {
                REPORT.set(Some(done_tx.clone()));
                setup();
                // idle here: nothing is on the NPU, nobody waits for this thread, and the loop ends when the Waiter
                // drops its end
                while go_rx.recv().is_ok() {
                    if done_tx.send(sync().map_err(Fault::Threw)).is_err() {
                        break;
                    }
                }
            })
            .map_err(|_| "no NPU helper thread".to_string())?;
        Ok(Waiter { go: Some(go), done, thread: Some(thread), limit, step, lost: false })
    }

    /// Has the thread wait for what has been queued. False when it cannot.
    pub fn start(&self) -> bool {
        !self.lost && self.go.as_ref().is_some_and(|go| go.send(()).is_ok())
    }

    /// The answer to the last start(), waited for no longer than the limit.
    pub fn wait(&mut self) -> Result<(), Fault> {
        let r = if self.lost {
            Err(Fault::Lost("it stopped answering earlier".into()))
        } else {
            match answer(&self.done, self.limit, self.step) {
                Answer::Got(r) => r,
                Answer::Gone => Err(Fault::Lost("the thread that waits for it has ended".into())),
                Answer::Silent => Err(Fault::Lost(format!(
                    "no answer in {} s (TORC_NPU_WAIT_S)",
                    self.limit.unwrap_or_default().as_secs_f32()
                ))),
            }
        };
        self.lost |= matches!(r, Err(Fault::Lost(_)));
        r
    }

    /// Ends the thread and waits for its end, unless it is lost: then it is left where it is.
    pub fn close(&mut self) {
        drop(self.go.take());
        if let Some(t) = self.thread.take()
            && !self.lost
        {
            let _ = t.join();
        }
    }
}

/// A call into the driver that has not returned yet.
struct Call {
    id: u64,
    what: &'static str,
    /// steps it has left
    left: u32,
}

/// The calls in progress. A plain list: there is one, or one a session.
struct Calls {
    next: u64,
    open: Vec<Call>,
}

impl Calls {
    const fn new() -> Calls {
        Calls { next: 0, open: Vec::new() }
    }

    fn enter(&mut self, what: &'static str, steps: u32) -> u64 {
        self.next += 1;
        self.open.push(Call { id: self.next, what, left: steps });
        self.next
    }

    fn leave(&mut self, id: u64) {
        self.open.retain(|c| c.id != id);
    }

    /// A step has passed: the first call that has run out of them, if any.
    fn step(&mut self) -> Option<&'static str> {
        for c in &mut self.open {
            c.left = c.left.saturating_sub(1);
        }
        self.open.iter().find(|c| c.left == 0).map(|c| c.what)
    }
}

static CALLS: Mutex<Calls> = Mutex::new(Calls::new());

fn calls() -> MutexGuard<'static, Calls> {
    CALLS.lock().unwrap_or_else(|p| p.into_inner())
}

/// Runs `body`, a call that can reach the driver, and ends the process if it has not returned after `secs` seconds
/// (None: no limit). `what` completes "no answer while ...".
pub fn watched<R>(what: &'static str, secs: Option<u32>, body: impl FnOnce() -> R) -> R {
    static WATCH: OnceLock<bool> = OnceLock::new();
    let on = |_: &u32| {
        *WATCH.get_or_init(|| {
            let watch = || {
                loop {
                    std::thread::sleep(STEP);
                    let late = calls().step();
                    if let Some(what) = late {
                        end(what);
                    }
                }
            };
            std::thread::Builder::new().name("torc-npu-watch".into()).spawn(watch).is_ok()
        })
    };
    let Some(secs) = secs.filter(on) else {
        return body();
    };
    struct Leave(u64);
    impl Drop for Leave {
        fn drop(&mut self) {
            calls().leave(self.0);
        }
    }
    // one more step than asked for: the first may be nearly over
    let _leave = Leave(calls().enter(what, secs.saturating_add(1)));
    body()
}

/// Ends the process: the thread stuck in the driver holds the engine's locks and cannot be taken back. At once,
/// without the exit handlers, because the backend's own would go to the driver and hang as well.
fn end(what: &str) -> ! {
    let why = format!(
        "npu: no answer while {what}, for the time TORC_NPU_WAIT_S allows. The engine cannot get its thread back from \
         the NPU's driver, so this process ends here (exit code {EXIT}). Start it again, with TORC_NPU=0 for the CPU \
         alone; if the NPU does not open again, restart the machine.\n"
    );
    // (a broken stderr must not keep the process from ending: eprintln would panic)
    let _ = std::io::Write::write_all(&mut std::io::stderr(), why.as_bytes());
    #[cfg(windows)]
    {
        #[allow(non_snake_case)]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn TerminateProcess(process: *mut std::ffi::c_void, code: u32) -> i32;
        }
        // SAFETY: this process's own pseudo handle
        unsafe { TerminateProcess(GetCurrentProcess(), EXIT as u32) };
        // not reached: a process may always end itself
        std::process::abort()
    }
    #[cfg(not(windows))]
    {
        unsafe extern "C" {
            fn _exit(code: i32) -> !;
        }
        // SAFETY: ends the process
        unsafe { _exit(EXIT) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    const MS: Duration = Duration::from_millis(1);
    /// Longer than any of these tests takes: a wait that needs it has failed.
    const LONG: Option<Duration> = Some(Duration::from_secs(60));

    #[test]
    fn a_wait_ends_with_or_without_an_answer() {
        let (tx, rx) = channel::<i32>();
        let t = Instant::now();
        assert_eq!(answer(&rx, Some(60 * MS), 20 * MS), Answer::Silent);
        assert!(t.elapsed() >= 60 * MS, "all three steps are waited for");
        tx.send(7).unwrap();
        assert_eq!(answer(&rx, Some(60 * MS), 20 * MS), Answer::Got(7));
        // an answer that comes some steps in
        let late = tx.clone();
        std::thread::spawn(move || {
            std::thread::sleep(50 * MS);
            late.send(8)
        });
        assert_eq!(answer(&rx, LONG, 5 * MS), Answer::Got(8));
        tx.send(9).unwrap();
        assert_eq!(answer(&rx, None, STEP), Answer::Got(9));
        drop(tx);
        assert_eq!(answer(&rx, LONG, STEP), Answer::Gone);
        assert_eq!(answer(&rx, None, STEP), Answer::Gone);
    }

    #[test]
    fn a_silent_waiter_is_lost_for_good() {
        // answers twice, then never again: the NPU that stops
        let mut n = 0;
        let sync = move || {
            n += 1;
            if n > 2 { park() } else { Ok(()) }
        };
        let mut w = Waiter::with(Some(500 * MS), 100 * MS, || {}, sync).unwrap();
        for _ in 0..2 {
            assert!(w.start());
            assert_eq!(w.wait(), Ok(()));
        }
        assert!(w.start());
        let e = w.wait().unwrap_err();
        assert!(matches!(&e, Fault::Lost(m) if m.contains("TORC_NPU_WAIT_S")), "{e:?}");
        // nothing more is started or waited for, and closing does not wait for the thread that is stuck
        assert!(!w.start());
        assert!(matches!(w.wait(), Err(Fault::Lost(_))));
        w.close();
    }

    #[test]
    fn a_waiter_passes_on_what_was_thrown_and_carries_on() {
        let mut n = 0;
        let sync = move || {
            n += 1;
            if n == 1 { Err("no map".to_string()) } else { Ok(()) }
        };
        let mut w = Waiter::with(LONG, STEP, || {}, sync).unwrap();
        assert!(w.start());
        assert_eq!(w.wait(), Err(Fault::Threw("no map".into())));
        assert!(w.start());
        assert_eq!(w.wait(), Ok(()));
        w.close();
        assert!(!w.start(), "closed");
    }

    #[test]
    fn an_abort_on_the_waiting_thread_comes_back_as_lost() {
        let sync = || {
            hand_back("ggml-hex: dsp-error");
            unreachable!("hand_back keeps this thread")
        };
        let mut w = Waiter::with(LONG, STEP, || {}, sync).unwrap();
        assert!(w.start());
        assert_eq!(w.wait(), Err(Fault::Lost("ggml-hex: dsp-error".into())));
        w.close();
        // on a thread that waits for nothing it returns
        hand_back("elsewhere");
    }

    #[test]
    fn a_waiting_thread_that_ends_is_noticed() {
        let sync = || -> Result<(), String> { std::panic::resume_unwind(Box::new("gone")) };
        let mut w = Waiter::with(LONG, STEP, || {}, sync).unwrap();
        assert!(w.start());
        assert!(matches!(w.wait(), Err(Fault::Lost(_))));
        w.close();
    }

    #[test]
    fn calls_run_out_of_steps_one_by_one() {
        let mut c = Calls::new();
        let a = c.enter("a", 2);
        let b = c.enter("b", 4);
        assert_eq!(c.step(), None);
        c.leave(a);
        // a has returned in time, so only b is counted on
        assert_eq!((c.step(), c.step()), (None, None));
        assert_eq!(c.step(), Some("b"));
        c.leave(b);
        assert_eq!(c.step(), None);
        assert!(c.open.is_empty());
    }

    #[test]
    fn a_watched_call_gives_its_value_and_is_struck_off() {
        assert_eq!(watched("adding", Some(60), || 2 + 2), 4);
        assert_eq!(watched("adding", None, || 2 + 2), 4);
        assert!(!calls().open.iter().any(|c| c.what == "adding"));
    }

    /// The body of the test below, in a process of its own: a call that never returns.
    #[test]
    #[ignore = "run by a_call_that_never_returns_ends_the_process"]
    fn stuck_in_the_driver() {
        watched("a test call hangs", Some(1), || park())
    }

    #[test]
    fn a_call_that_never_returns_ends_the_process() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "platform::npu::wait::tests::stuck_in_the_driver", "--ignored", "--nocapture"])
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(EXIT), "{err}");
        assert!(err.contains("no answer while a test call hangs"), "{err}");
    }
}
