// The parallel sum of bench/threads/sum.nls with std::thread: same work, same split.
use std::thread;

fn part(lo: i64, hi: i64) -> i64 {
    let mut s = 0i64;
    for i in lo..hi {
        s += (i * i) % 1000003;
    }
    s
}

fn main() {
    let n: i64 = std::env::args().nth(1).map(|a| a.parse().unwrap()).unwrap_or_else(|| {
        thread::available_parallelism().map(|p| p.get() as i64).unwrap_or(1)
    });
    let total: i64 = 400_000_000;
    let mut ts = Vec::new();
    for k in 0..n {
        let lo = total / n * k;
        let hi = if k == n - 1 { total } else { total / n * (k + 1) };
        ts.push(thread::spawn(move || part(lo, hi)));
    }
    let s: i64 = ts.into_iter().map(|t| t.join().unwrap()).sum();
    println!("{}", s);
}
