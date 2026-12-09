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

use crate::Model;
use crate::forward::Seq;
use std::sync::{Condvar, Mutex};

/// What the turn's lock guards.
struct Inner {
    /// tickets handed out, and the ticket whose holder may take the turn now
    next: u64,
    serving: u64,
    /// whether a slot holds the turn
    held: bool,
    /// the slot whose sequence the model holds
    owner: usize,
    /// the sequences of the other slots (None for the owner's, which is in the model)
    parked: Vec<Option<Seq>>,
    /// shared by every slot, and handed to the one holding the turn (it swaps them into its own fields): the tokens of
    /// the states saved on disk (markfile), which any slot may save or load
    saved: Vec<Vec<u32>>,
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
        let inner = Inner { next: 0, serving: 0, held: false, owner: 0, parked, saved };
        Turn { inner: Mutex::new(inner), cv: Condvar::new(), model }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Takes the turn for `slot`, waiting behind the slots that asked first; the model then holds slot's sequence, and
    /// `saved` the shared list (its own is left in the turn until give).
    pub fn take(&self, slot: usize, saved: &mut Vec<Vec<u32>>) {
        let mut g = self.lock();
        let ticket = g.next;
        g.next += 1;
        while g.held || g.serving != ticket {
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        g.held = true;
        if g.owner != slot {
            let mut s = g.parked[slot].take().expect("a parked slot holds its sequence");
            // SAFETY: the turn is held (just above), so no slot is using the model; see the Send impl
            unsafe { (*self.model).seq_swap(&mut s) };
            let was = std::mem::replace(&mut g.owner, slot);
            g.parked[was] = Some(s);
        }
        std::mem::swap(&mut g.saved, saved);
    }

    /// Gives the turn up (the model keeps this slot's sequence until another slot takes the turn), handing back the
    /// shared list.
    pub fn give(&self, saved: &mut Vec<Vec<u32>>) {
        let mut g = self.lock();
        debug_assert!(g.held);
        std::mem::swap(&mut g.saved, saved);
        g.held = false;
        g.serving += 1;
        drop(g);
        self.cv.notify_all();
    }

    /// Whether another slot is waiting for the turn (the caller holds it).
    pub fn wanted(&self) -> bool {
        let g = self.lock();
        g.next > g.serving + 1
    }

    /// A pause by the slot holding the turn: when another slot is waiting, gives the turn up and queues behind it.
    pub fn pause(&self, slot: usize, saved: &mut Vec<Vec<u32>>) {
        if self.wanted() {
            self.give(saved);
            self.take(slot, saved);
        }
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
}
