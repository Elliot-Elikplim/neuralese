// The counter benchmark of bench/threads/mutex.nls: 4 million increments split across N threads, each through a
// std::sync::Mutex<i64> and an AtomicI64 (sequentially consistent, as in Neuralese).
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

fn main() {
    let n: i64 = std::env::args().nth(1).map(|a| a.parse().unwrap()).unwrap_or_else(|| {
        thread::available_parallelism().map(|p| p.get() as i64).unwrap_or(1)
    });
    let total: i64 = 4_000_000;
    let m = Arc::new(Mutex::new(0i64));
    let at = Arc::new(AtomicI64::new(0));
    let mut ts = Vec::new();
    for k in 0..n {
        let count = if k == n - 1 { total - total / n * (n - 1) } else { total / n };
        let (m, at) = (Arc::clone(&m), Arc::clone(&at));
        ts.push(thread::spawn(move || {
            for _ in 0..count {
                *m.lock().unwrap() += 1;
                at.fetch_add(1, Ordering::SeqCst);
            }
        }));
    }
    for t in ts {
        t.join().unwrap();
    }
    println!("{}", *m.lock().unwrap() + at.load(Ordering::SeqCst));
}
