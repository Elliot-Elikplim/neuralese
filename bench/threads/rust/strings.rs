// The string loop of bench/threads/strings.nls with std::thread: the same strings made the same way
// (two numbers turned into text and joined with "-"), then freed.
use std::thread;

fn work(lo: i64, hi: i64) -> i64 {
    let mut n = 0i64;
    for i in lo..hi {
        let s = i.to_string() + "-" + &(i % 97).to_string();
        n += std::hint::black_box(s).len() as i64;
    }
    n
}

fn main() {
    let n: i64 = std::env::args().nth(1).map(|a| a.parse().unwrap()).unwrap_or_else(|| {
        thread::available_parallelism().map(|p| p.get() as i64).unwrap_or(1)
    });
    let total: i64 = 16_000_000;
    let mut ts = Vec::new();
    for k in 0..n {
        let lo = total / n * k;
        let hi = if k == n - 1 { total } else { total / n * (k + 1) };
        ts.push(thread::spawn(move || work(lo, hi)));
    }
    let s: i64 = ts.into_iter().map(|t| t.join().unwrap()).sum();
    println!("{}", s);
}
