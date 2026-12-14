// The channel benchmark of bench/threads/channel.nls with std::sync::mpsc::sync_channel: the same 4 million ints
// from N producers through a channel holding at most 1024, summed by the main thread.
use std::sync::mpsc::sync_channel;
use std::thread;

fn main() {
    let n: i64 = std::env::args().nth(1).map(|a| a.parse().unwrap()).unwrap_or_else(|| {
        thread::available_parallelism().map(|p| p.get() as i64).unwrap_or(1)
    });
    let total: i64 = 4_000_000;
    let (tx, rx) = sync_channel::<i64>(1024);
    let mut ts = Vec::new();
    for k in 0..n {
        let lo = total / n * k;
        let hi = if k == n - 1 { total } else { total / n * (k + 1) };
        let tx = tx.clone();
        ts.push(thread::spawn(move || {
            for i in lo..hi {
                tx.send(i).unwrap();
            }
        }));
    }
    drop(tx);
    let mut s = 0i64;
    for _ in 0..total {
        s += rx.recv().unwrap();
    }
    for t in ts {
        t.join().unwrap();
    }
    println!("{}", s);
}
