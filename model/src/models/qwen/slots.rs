//! slots.rs - several conversations held at once on one model (TORC_SLOTS=N, the shared engine, on one machine or two).
//!
//! Each slot is an Engine of its own (serve.rs), with its own conversation: the tokens its state has read, its marks,
//! its turn count. They share one Model through a turn, a fair first-come lock: only the slot holding the turn runs the
//! model, and a slot that takes the turn finds its own sequence in it. The model holds one sequence at a time (each
//! layer's keys and values or DeltaNet state, and the rest forward::Seq lists); the others wait in the turn, parked. A
//! slot whose sequence is not the one the model holds swaps it in as it takes the turn (Model::seq_swap: the buffers
//! move, nothing is copied), so every reply is computed exactly as it would be alone.
//!
//! A slot gives the turn up at its pauses (after each token it writes, and between the blocks of a prompt it reads:
//! every block on one machine, at most once a TORC_SLOT_SLICE over two) when another slot is waiting for it, and
//! queues again behind it: two replies written at once go a token each in turn. With nobody waiting, a pause costs a
//! lock and a comparison.
//!
//! That order counts turns, and turns are not the same size: a reply's is one pass (a token, or a token and its
//! drafts), a prompt's is a whole block, which takes as long as dozens of passes. A chat that reads a long document
//! beside chats that write therefore gets nearly all of the model. TORC_SLOT_FAIR=1 shares the model out by time
//! instead (Fair): each slot's seconds on the model are counted, a pause gives the turn up only to a slot that has
//! had less, and the turn goes to the waiting slot that has had the least. A request joins a little behind the
//! least of the slots at work (TORC_SLOT_START), so its own first words come before the others go on. The order of
//! the turns changes and nothing else: each slot's passes are the ones it would run alone.

use crate::Model;
use crate::forward::Seq;
use std::sync::{Condvar, Mutex};
use std::time::Instant;

/// TORC_SLOT_FAIR: what sharing the turn by time keeps.
struct Fair {
    /// each slot's seconds on the model, counted from where it last joined (Inner::join)
    used: Vec<f64>,
    /// when the holder took the turn
    since: Instant,
    /// a request's head start in seconds (TORC_SLOT_START): it joins that far behind the clock
    start: f64,
    /// the least time any slot at work has had, which never goes back: where "now" is for a slot that joins. Without
    /// it a request would start ahead of the one that joined a moment before, itself still ahead by its own head
    /// start, and four requests at once would start two, four and six seconds ahead of the first
    clock: f64,
}

impl Fair {
    /// The holder's seconds on the model in the turn it holds now. The tests of the queue keep a clock of their own
    /// (Turn::charge), so that their counts are exact: there this is nothing.
    fn turn(&self) -> f64 {
        if cfg!(test) { 0.0 } else { self.since.elapsed().as_secs_f64() }
    }
}

/// What the turn's lock guards.
struct Inner {
    /// tickets handed out
    next: u64,
    /// the slots waiting for the turn, each with its ticket, in the order they asked
    waiting: Vec<(usize, u64)>,
    /// whether a slot holds the turn
    held: bool,
    /// the slot whose sequence the model holds
    owner: usize,
    /// the sequences of the other slots (None for the owner's, which is in the model)
    parked: Vec<Option<Seq>>,
    /// shared by every slot, and handed to the one holding the turn (it swaps them into its own fields): the tokens of
    /// the states saved on disk (markfile), which any slot may save or load
    saved: Vec<Vec<u32>>,
    /// TORC_SLOT_FAIR: the turn by time (None: in the order asked for)
    fair: Option<Fair>,
}

impl Inner {
    /// The ticket the turn goes to next: the first that asked or, by time, the waiting slot that has had the least
    /// (of two equals, the one that asked first).
    fn first(&self) -> Option<u64> {
        match &self.fair {
            None => self.waiting.first().map(|w| w.1),
            Some(f) => {
                self.waiting.iter().min_by(|a, b| f.used[a.0].total_cmp(&f.used[b.0]).then(a.1.cmp(&b.1))).map(|w| w.1)
            }
        }
    }

    /// By time: a slot that starts a request joins its head start behind the clock, which is first brought up to the
    /// least of the slots at work (the holder, with its turn so far, and the waiting ones). What the slot used for
    /// earlier requests is forgotten: a chat is not held back now for a document it read an hour ago.
    fn join(&mut self, slot: usize) {
        let holder = self.held.then_some(self.owner);
        let Some(f) = self.fair.as_mut() else { return };
        let now = holder.map(|h| f.used[h] + f.turn());
        let least = self.waiting.iter().map(|w| f.used[w.0]).chain(now).fold(f64::INFINITY, f64::min);
        if least.is_finite() {
            f.clock = f.clock.max(least);
        }
        f.used[slot] = f.clock - f.start;
    }

    /// The holder lets the turn go: its time is counted, and the shared list comes back.
    fn let_go(&mut self, saved: &mut Vec<Vec<u32>>) {
        debug_assert!(self.held);
        let owner = self.owner;
        if let Some(f) = self.fair.as_mut() {
            f.used[owner] += f.turn();
        }
        std::mem::swap(&mut self.saved, saved);
        self.held = false;
    }
}

/// The turn on one model, for `n` slots.
pub struct Turn {
    inner: Mutex<Inner>,
    cv: Condvar,
    model: *mut Model,
}

// SAFETY: the model behind the pointer is reached only by the slot holding the turn (and by the turn itself, under its
// lock, as a slot takes it), so no two threads ever use it at once; the lock and the condition variable order every
// handover.
unsafe impl Send for Turn {}
unsafe impl Sync for Turn {}

impl Turn {
    /// A turn for `parked.len()` slots on `model`, whose current sequence is slot 0's; `parked` holds the others'
    /// (index 0 is None). The model must outlive every slot (the server's model lives as long as the process).
    pub fn new(model: *mut Model, parked: Vec<Option<Seq>>, saved: Vec<Vec<u32>>) -> Turn {
        assert!(parked.first().is_some_and(|s| s.is_none()) && parked[1..].iter().all(|s| s.is_some()));
        let inner = Inner { next: 0, waiting: Vec::new(), held: false, owner: 0, parked, saved, fair: None };
        Turn { inner: Mutex::new(inner), cv: Condvar::new(), model }
    }

    /// The same turn shared out by time (TORC_SLOT_FAIR), with a head start of `start` seconds for each request.
    pub fn fair(self, start: f64) -> Turn {
        let mut inner = self.inner.into_inner().unwrap_or_else(|p| p.into_inner());
        inner.fair = Some(Fair { used: vec![0.0; inner.parked.len()], since: Instant::now(), start, clock: 0.0 });
        Turn { inner: Mutex::new(inner), cv: self.cv, model: self.model }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Takes the turn for `slot` as its request starts, waiting behind the slots that asked first (by time: until it
    /// is the waiting slot that has had the least); the model then holds slot's sequence, and `saved` the shared list
    /// (its own is left in the turn until give).
    pub fn take(&self, slot: usize, saved: &mut Vec<Vec<u32>>) {
        self.wait(slot, saved, false)
    }

    /// take, for a request that starts or (`pause`) for the slot holding the turn, which lets it go and is in the
    /// queue again in the same step, so no slot can take two turns while this one is between the two.
    fn wait(&self, slot: usize, saved: &mut Vec<Vec<u32>>, pause: bool) {
        let mut g = self.lock();
        if pause {
            g.let_go(saved);
            self.cv.notify_all();
        } else {
            g.join(slot);
        }
        let ticket = g.next;
        g.next += 1;
        g.waiting.push((slot, ticket));
        while g.held || g.first() != Some(ticket) {
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        g.waiting.retain(|w| w.1 != ticket);
        g.held = true;
        if g.owner != slot {
            // a turn with no model behind it (the tests of the queue alone) has no sequences to exchange
            if cfg!(test) && self.model.is_null() {
                g.owner = slot;
            } else {
                let mut s = g.parked[slot].take().expect("a parked slot holds its sequence");
                // SAFETY: the turn is held (just above), so no slot is using the model; see the Send impl
                unsafe { (*self.model).seq_swap(&mut s) };
                let was = std::mem::replace(&mut g.owner, slot);
                g.parked[was] = Some(s);
            }
        }
        if let Some(f) = g.fair.as_mut() {
            f.clock = f.clock.max(f.used[slot]);
            f.since = Instant::now();
        }
        std::mem::swap(&mut g.saved, saved);
    }

    /// Gives the turn up (the model keeps this slot's sequence until another slot takes the turn), handing back the
    /// shared list.
    pub fn give(&self, saved: &mut Vec<Vec<u32>>) {
        let mut g = self.lock();
        g.let_go(saved);
        drop(g);
        self.cv.notify_all();
    }

    /// Whether the slot holding the turn (the caller) should give it up at its next pause: another slot is waiting
    /// or, by time, a waiting slot has had less of the model than the holder has now.
    pub fn wanted(&self) -> bool {
        let g = self.lock();
        match &g.fair {
            None => !g.waiting.is_empty(),
            Some(f) => {
                let mine = f.used[g.owner] + f.turn();
                g.waiting.iter().any(|w| f.used[w.0] < mine)
            }
        }
    }

    /// Whether any slot is waiting for the turn (the caller holds it), whoever's turn is next.
    pub fn others(&self) -> bool {
        !self.lock().waiting.is_empty()
    }

    /// A pause by the slot holding the turn: when another slot should have it (wanted), gives the turn up and queues
    /// again (handing the shared list over and taking it back, as give and take do).
    pub fn pause(&self, slot: usize, saved: &mut Vec<Vec<u32>>) {
        if self.wanted() {
            self.wait(slot, saved, true);
        }
    }

    /// The tests' clock: `secs` more on the model for the slot holding the turn.
    #[cfg(test)]
    fn charge(&self, secs: f64) {
        let mut g = self.lock();
        let owner = g.owner;
        if let Some(f) = g.fair.as_mut() {
            f.used[owner] += secs;
        }
    }

    /// A turn for `n` slots with no model behind it: the queue alone.
    #[cfg(test)]
    fn bare(n: usize) -> Turn {
        let inner = Inner {
            next: 0,
            waiting: Vec::new(),
            held: false,
            owner: 0,
            parked: (0..n).map(|_| None).collect(),
            saved: Vec::new(),
            fair: None,
        };
        Turn { inner: Mutex::new(inner), cv: Condvar::new(), model: std::ptr::null_mut() }
    }
}

/// The model as each slot's Engine reaches it: owned (one slot, the server as it always was), or shared through a
/// turn (TORC_SLOTS).
pub enum Mref {
    Own(Box<Model>),
    /// SAFETY contract: dereferenced only by the slot holding the turn
    Shared(*mut Model),
}

// SAFETY: a shared model is used only by the slot holding the turn (see Turn); an owned one is the slot's own.
unsafe impl Send for Mref {}

impl std::ops::Deref for Mref {
    type Target = Model;
    fn deref(&self) -> &Model {
        match self {
            Mref::Own(m) => m,
            // SAFETY: see the Shared variant
            Mref::Shared(p) => unsafe { &**p },
        }
    }
}

impl std::ops::DerefMut for Mref {
    fn deref_mut(&mut self) -> &mut Model {
        match self {
            Mref::Own(m) => m,
            // SAFETY: see the Shared variant
            Mref::Shared(p) => unsafe { &mut **p },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The turn's queue on its own (no model: no slot ever needs a swap, since slot 0 owns and is the only taker in
    /// the first part, and the second part checks the order of a queue of waiters).
    #[test]
    fn the_turn_goes_in_the_order_it_was_asked_for() {
        let t = std::sync::Arc::new(Turn::new(std::ptr::null_mut(), vec![None], vec![vec![7]]));
        let mut mine = Vec::new();
        t.take(0, &mut mine);
        assert_eq!(mine, vec![vec![7]], "the holder has the shared list");
        assert!(!t.wanted());
        t.pause(0, &mut mine);
        assert_eq!(mine, vec![vec![7]], "a pause with nobody waiting keeps the turn");
        // three waiters queue behind the holder, in order
        let order = std::sync::Arc::new(Mutex::new(Vec::new()));
        let hs: Vec<_> = (1..=3)
            .map(|k| {
                let (tk, order) = (t.clone(), order.clone());
                let h = std::thread::spawn(move || {
                    let mut s = Vec::new();
                    tk.take(0, &mut s);
                    order.lock().unwrap().push(k);
                    tk.give(&mut s);
                });
                // each one's ticket is taken before the next starts
                while t.lock().next < k as u64 + 1 {
                    std::thread::yield_now();
                }
                h
            })
            .collect();
        assert!(t.wanted());
        t.give(&mut mine);
        hs.into_iter().for_each(|h| h.join().unwrap());
        assert_eq!(*order.lock().unwrap(), vec![1, 2, 3]);
        let mut back = Vec::new();
        t.take(0, &mut back);
        assert_eq!(back, vec![vec![7]], "the list went round and came back");
    }

    /// Waits until `n` slots are waiting for the turn.
    fn waiting(t: &Turn, n: usize) {
        while t.lock().waiting.len() < n {
            std::thread::yield_now();
        }
    }

    /// A writer: `passes` passes of `secs` each on slot `slot`, counted in `done`, with a pause after each.
    fn writer(
        t: &std::sync::Arc<Turn>,
        slot: usize,
        passes: usize,
        secs: f64,
        done: &std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) -> std::thread::JoinHandle<()> {
        let (t, done) = (t.clone(), done.clone());
        std::thread::spawn(move || {
            let mut s = Vec::new();
            t.take(slot, &mut s);
            for _ in 0..passes {
                t.charge(secs);
                done.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                t.pause(slot, &mut s);
            }
            t.give(&mut s);
        })
    }

    /// In the order asked for, a prompt's block and a reply's pass are a turn each: beside a reader, a writer gets
    /// one pass a block.
    #[test]
    fn in_order_a_writer_gets_one_pass_for_each_block() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let t = std::sync::Arc::new(Turn::bare(2));
        let done = std::sync::Arc::new(AtomicUsize::new(0));
        let mut mine = Vec::new();
        t.take(0, &mut mine);
        let h = writer(&t, 1, 5, 0.1, &done);
        waiting(&t, 1);
        for block in 1..=3 {
            // the reader's block, then its pause: the writer's one pass, and the reader is next again
            t.pause(0, &mut mine);
            assert_eq!(done.load(SeqCst), block);
        }
        t.give(&mut mine);
        h.join().unwrap();
        assert_eq!(done.load(SeqCst), 5);
    }

    /// By time, a block of one second buys each of two writers a second of passes before the reader's next block.
    #[test]
    fn by_time_the_writers_get_what_the_reader_had() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let t = std::sync::Arc::new(Turn::bare(3).fair(0.0));
        let done = [std::sync::Arc::new(AtomicUsize::new(0)), std::sync::Arc::new(AtomicUsize::new(0))];
        let mut mine = Vec::new();
        t.take(0, &mut mine);
        let hs = [writer(&t, 1, 15, 0.1, &done[0]), writer(&t, 2, 15, 0.1, &done[1])];
        waiting(&t, 2);
        // the reader's block of a second, then its pause: it has the turn again once both writers have had a second
        t.charge(1.0);
        t.pause(0, &mut mine);
        for d in &done {
            // ten passes of a tenth come to just under a second as floats add them, so the eleventh crosses it
            let n = d.load(SeqCst);
            assert!((10..=11).contains(&n), "{n} passes for a block of one second");
        }
        t.give(&mut mine);
        hs.into_iter().for_each(|h| h.join().unwrap());
        assert_eq!(done[0].load(SeqCst) + done[1].load(SeqCst), 30);
    }

    /// By time, requests that start together start level: none is ahead of another by a head start of its own.
    #[test]
    fn by_time_requests_that_start_together_start_level() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let t = std::sync::Arc::new(Turn::bare(4).fair(1.0));
        let done: Vec<_> = (0..3).map(|_| std::sync::Arc::new(AtomicUsize::new(0))).collect();
        let mut mine = Vec::new();
        t.take(0, &mut mine);
        let hs: Vec<_> = (0..3)
            .map(|i| {
                let h = writer(&t, i + 1, 6, 0.3, &done[i]);
                waiting(&t, i + 1);
                h
            })
            .collect();
        // the first slot's pass, then its pause: each of the others has a pass, and the first is next again (the last
        // of them a second pass, since after its first nobody had had less)
        t.charge(0.3);
        t.pause(0, &mut mine);
        let n: Vec<usize> = done.iter().map(|d| d.load(SeqCst)).collect();
        assert_eq!(n, vec![1, 1, 2], "passes before the first slot's second turn");
        t.give(&mut mine);
        hs.into_iter().for_each(|h| h.join().unwrap());
    }

    /// By time, a request that starts beside a slot at work is its head start ahead, and no more.
    #[test]
    fn by_time_a_new_request_has_its_head_start() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let t = std::sync::Arc::new(Turn::bare(2).fair(0.5));
        let done = std::sync::Arc::new(AtomicUsize::new(0));
        let mut mine = Vec::new();
        t.take(0, &mut mine);
        // three seconds alone count for nothing against a slot that joins afterwards
        t.charge(3.0);
        let h = writer(&t, 1, 8, 0.2, &done);
        waiting(&t, 1);
        t.pause(0, &mut mine);
        // the new slot joined half a second behind: passes of 0.2 s take it past the holder with its third
        assert_eq!(done.load(SeqCst), 3);
        t.give(&mut mine);
        h.join().unwrap();
        assert_eq!(done.load(SeqCst), 8);
    }
}
