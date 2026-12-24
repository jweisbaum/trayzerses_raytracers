//! Merge compatible waves from independent solvers. No sender waits for a
//! particular peer: searches can finish, cancel, or switch to CPU at any time.
use super::{Backend, Kernel, Scene};
use crate::Geometry;
use std::cell::RefCell;
use std::collections::HashMap;
use std::future::{poll_fn, Future};
use std::sync::{
    atomic::{AtomicUsize, Ordering::Relaxed},
    mpsc, Arc, Condvar, Mutex,
};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

type Answer = Result<Vec<f32>, String>;
type WeakScene = std::sync::Weak<std::sync::OnceLock<Result<super::scene::Packed, String>>>;

// Keep one grid warm between calls and reuse any other live grids if
// carriers with different geometries or step sizes are interleaved.
#[derive(Default)]
struct Slot {
    latest: Option<Scene>,
    live: HashMap<(Geometry, u64), WeakScene>,
}

#[derive(Default)]
pub(crate) struct Batch {
    // Scalar, magnetic, K scalar and K magnetic have different headers.
    scenes: [Mutex<Slot>; 4],
    waiting: Mutex<Vec<Request>>,
    ready: Condvar,
    active: AtomicUsize,
    submissions: AtomicUsize,
    mixed: AtomicUsize,
}
struct Request {
    backend: Backend,
    kernel: Kernel,
    owner: Option<Scene>,
    table: Vec<f32>,
    inputs: Vec<f32>,
    count: usize,
    stride: usize,
    mhz: f64,
    reply: Reply,
}
enum Reply {
    Worker(mpsc::Sender<Answer>),
    Local(usize),
}
/// Local to one survey call. Each carrier runs until it has rows ready for
/// the device, then yields. No sleeping threads or rendezvous timers are
/// needed: the driver owns all the producers and drains them synchronously.
#[derive(Default)]
pub(crate) struct Wave {
    requests: RefCell<Vec<Request>>,
    answers: RefCell<Vec<Option<Answer>>>,
}

/// Ordinary surveys and callbacks have no local queue. All their dispatches
/// are synchronous, including the existing coalescing path for homing.
pub(crate) fn immediate<T>(f: impl Future<Output = T>) -> T {
    match std::pin::pin!(f).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(value) => value,
        Poll::Pending => unreachable!("only an explicit wave can suspend a survey"),
    }
}

impl Wave {
    /// Keep a bounded set of active flights. Compact launches cost one
    /// slot, plotted launches four. Refill as soon as a carrier completes.
    pub(crate) fn run<T, F: Future<Output = T>>(
        &self,
        batch: &Batch,
        jobs: impl Iterator<Item = (usize, F)>,
    ) -> Vec<T> {
        let cap = crate::BatchResources::current().trace_rows(44);
        let mut pending = jobs.enumerate().peekable();
        let mut active = Vec::new();
        let mut results = Vec::new();
        let mut used = 0;
        let mut cx = Context::from_waker(Waker::noop());
        loop {
            while let Some((_, (cost, _))) = pending.peek() {
                let cost = (*cost).clamp(1, cap);
                if cost + used > cap {
                    break;
                }
                let (id, (_, future)) = pending.next().unwrap();
                used += cost;
                active.push((id, cost, Box::pin(future)));
                results.push(None);
            }
            if active.is_empty() {
                break;
            }
            active.retain_mut(|(id, cost, task)| match task.as_mut().poll(&mut cx) {
                Poll::Ready(result) => {
                    results[*id] = Some(result);
                    used -= *cost;
                    false
                }
                Poll::Pending => true,
            });
            // Every pending task has enqueued exactly one request. The next
            // poll always has its answer, even after a device failure.
            let requests = self.requests.take();
            debug_assert_eq!(active.len(), requests.len());
            let mut answers = self.answers.borrow_mut();
            debug_assert!(answers.iter().all(Option::is_none));
            answers.resize_with(requests.len(), || None);
            batch.flush(requests, &mut answers);
        }
        results.into_iter().map(Option::unwrap).collect()
    }
}

impl Request {
    fn compatible(&self, other: &Self) -> bool {
        self.backend == other.backend
            && self.kernel == other.kernel
            && self.stride == other.stride
            && match (&self.owner, &other.owner) {
                (Some(a), Some(b)) => {
                    Arc::ptr_eq(a,b)
                    // Do not mix restart and continuation checkpoint formats.
                    && (self.inputs[8] > 0.) == (other.inputs[8] > 0.)
                }
                (None, None) => self.kernel == Kernel::Fermat,
                _ => false,
            }
    }
    fn limit(&self) -> usize {
        if self.kernel == Kernel::Fermat {
            super::fermat::max_angles()
        } else {
            crate::BatchResources::current().trace_rows(self.stride)
        }
    }
}

pub(crate) struct Participant<'a>(&'a Batch);
impl Drop for Participant<'_> {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Relaxed);
        self.0.ready.notify_all();
    }
}
impl Batch {
    pub(crate) fn enter(&self) -> Participant<'_> {
        self.active.fetch_add(1, Relaxed);
        Participant(self)
    }
    // Large maps can fill the entire device allowance at one frequency.
    // Reserve room for peers without increasing the existing dispatch cap.
    pub(crate) fn wave_limit(&self, limit: usize) -> usize {
        (limit / self.active.load(Relaxed).max(1)).max(1)
    }
    pub(crate) fn stats(&self) -> (usize, usize) {
        (self.submissions.load(Relaxed), self.mixed.load(Relaxed))
    }
    pub(crate) fn scene(&self, e: &crate::Engine<'_>) -> Scene {
        let s = &e.settings;
        let index =
            2 * usize::from(s.method == crate::Method::K) + usize::from(super::scene::magnetic(e));
        let mut slot = self.scenes[index].lock().unwrap_or_else(|p| p.into_inner());
        let key = (s.geometry, s.step_km.to_bits());
        let scene = slot
            .live
            .get(&key)
            .and_then(WeakScene::upgrade)
            .unwrap_or_else(|| {
                let scene = Scene::default();
                if slot.live.len() == slot.live.capacity() {
                    slot.live.retain(|_, grid| grid.strong_count() > 0);
                }
                slot.live.insert(key, Arc::downgrade(&scene));
                scene
            });
        slot.latest = Some(scene.clone());
        scene
    }

    pub(crate) async fn dispatch(
        &self,
        backend: Backend,
        kernel: Kernel,
        owner: Option<&Scene>,
        scene: &[f32],
        inputs: &[f32],
        count: usize,
        len: usize,
        mhz: f64,
        wave: Option<&Wave>,
    ) -> Answer {
        if wave.is_none() && self.active.load(Relaxed) <= 1 {
            self.submissions.fetch_add(1, Relaxed);
            return super::submit(backend, kernel, scene, inputs, len, count, owner);
        }
        let request = |reply| Request {
            backend,
            kernel,
            owner: owner.cloned(),
            table: if owner.is_none() {
                scene.to_vec()
            } else {
                Vec::new()
            },
            inputs: inputs.to_vec(),
            count,
            stride: len / count,
            mhz,
            reply,
        };
        if let Some(wave) = wave {
            // All local producers run on this thread. A single yield gives
            // the driver time to submit and scatter into indexed slots.
            let index = wave.requests.borrow().len();
            wave.requests
                .borrow_mut()
                .push(request(Reply::Local(index)));
            let mut queued = true;
            return poll_fn(|_| {
                if std::mem::take(&mut queued) {
                    Poll::Pending
                } else {
                    Poll::Ready(
                        wave.answers.borrow_mut()[index]
                            .take()
                            .expect("missing wave result"),
                    )
                }
            })
            .await;
        }
        let (tx, rx) = mpsc::channel();
        self.enqueue(request(Reply::Worker(tx)));
        rx.recv()
            .unwrap_or_else(|_| Err("frequency wave interrupted".into()))
    }

    fn enqueue(&self, request: Request) {
        let mut pending = self.waiting.lock().unwrap_or_else(|p| p.into_inner());
        let leader = pending.is_empty();
        pending.push(request);
        if leader {
            // Bound the wait even when the other workers are doing CPU work
            // or blocked inside a nested Rayon computation.
            let (mut pending, _) = self
                .ready
                .wait_timeout_while(pending, Duration::from_micros(650), |queue| {
                    queue.len() < self.active.load(Relaxed)
                })
                .unwrap_or_else(|p| p.into_inner());
            // Start the next collection window after readback. Otherwise
            // the timer expires while peers still await this submission.
            self.flush(std::mem::take(&mut *pending), &mut []);
            drop(pending);
        } else {
            if pending.len() >= self.active.load(Relaxed) {
                self.ready.notify_all();
            }
            drop(pending);
        }
    }

    // Both interactive searches and cooperative surveys use exactly the
    // same compatibility checks, device limits and result scattering.
    fn flush(&self, mut wave: Vec<Request>, answers: &mut [Option<Answer>]) {
        while let Some(first) = wave.pop() {
            let limit = first.limit();
            let mut count = first.count;
            let mut words = first.table.len();
            let mut group = vec![first];
            let mut rest = Vec::new();
            while let Some(next) = wave.pop() {
                if group[0].compatible(&next)
                    && count + next.count <= limit
                    && words + next.table.len() <= 1 << 24
                {
                    count += next.count;
                    words += next.table.len();
                    group.push(next);
                } else {
                    rest.push(next);
                }
            }
            self.submit(group, count, words, answers);
            wave = rest;
        }
    }

    fn submit(
        &self,
        group: Vec<Request>,
        count: usize,
        words: usize,
        answers: &mut [Option<Answer>],
    ) {
        let first = &group[0];
        let mut table = Vec::with_capacity(words);
        let mut inputs = Vec::with_capacity(first.inputs.len() / first.count * count);
        for part in &group {
            let start = inputs.len();
            inputs.extend_from_slice(&part.inputs);
            if first.kernel == Kernel::Fermat {
                // Angular integrals carry offsets into per-carrier columns.
                let base = table.len() as f32;
                for row in inputs[start..].chunks_exact_mut(5) {
                    row[3] += base;
                    row[4] += base;
                }
                table.extend_from_slice(&part.table);
            }
        }
        let owner = first.owner.as_ref();
        let scene = match owner {
            Some(s) => s.get().unwrap().as_ref().unwrap().words.as_slice(),
            None => &table,
        };
        self.submissions.fetch_add(1, Relaxed);
        if group.iter().any(|p| p.mhz != first.mhz) {
            self.mixed.fetch_add(1, Relaxed);
        }
        let out = super::submit(
            first.backend,
            first.kernel,
            scene,
            &inputs,
            count * first.stride,
            count,
            owner,
        );
        let mut offset = 0;
        for part in group {
            let end = offset + part.count * part.stride;
            let result = match &out {
                Ok(all) => all
                    .get(offset..end)
                    .map(<[f32]>::to_vec)
                    .ok_or_else(|| "short frequency result".to_string()),
                Err(e) => Err(e.clone()),
            };
            match part.reply {
                Reply::Local(i) => answers[i] = Some(result),
                Reply::Worker(tx) => {
                    let _ = tx.send(result);
                }
            }
            offset = end;
        }
    }
}
