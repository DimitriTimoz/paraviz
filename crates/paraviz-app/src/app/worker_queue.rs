use std::sync::{Arc, Condvar, Mutex};

type Job = Box<dyn FnOnce() + Send>;

#[derive(Default)]
struct Queue {
    pending: Option<Job>,
    closed: bool,
}

/// Runs one long operation at a time and keeps only the latest submitted job.
pub(super) struct WorkerQueue {
    state: Arc<(Mutex<Queue>, Condvar)>,
}

impl WorkerQueue {
    pub(super) fn new() -> Self {
        let state = Arc::new((Mutex::new(Queue::default()), Condvar::new()));
        let worker = Arc::clone(&state);
        std::thread::spawn(move || {
            let (queue, ready) = &*worker;
            loop {
                let mut queue = ready
                    .wait_while(queue.lock().unwrap(), |queue| {
                        queue.pending.is_none() && !queue.closed
                    })
                    .unwrap();
                if queue.closed {
                    return;
                }
                let job = queue.pending.take().unwrap();
                drop(queue);
                job();
            }
        });
        Self { state }
    }

    pub(super) fn submit(&self, job: impl FnOnce() + Send + 'static) {
        let (queue, ready) = &*self.state;
        queue.lock().unwrap().pending = Some(Box::new(job));
        ready.notify_one();
    }

    pub(super) fn clear_pending(&self) {
        self.state.0.lock().unwrap().pending = None;
    }
}

impl Drop for WorkerQueue {
    fn drop(&mut self) {
        let (queue, ready) = &*self.state;
        let mut queue = queue.lock().unwrap();
        queue.pending = None;
        queue.closed = true;
        ready.notify_one();
    }
}
