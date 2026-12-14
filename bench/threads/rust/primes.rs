// The parallel segmented sieve of bench/threads/primes.nls with std::thread: same algorithm, same split.
use std::sync::Arc;
use std::thread;

fn small_primes(limit: usize) -> Vec<i64> {
    let mut mark = vec![true; limit + 1];
    let mut ps = Vec::new();
    for i in 2..=limit {
        if mark[i] {
            ps.push(i as i64);
            let mut j = i * i;
            while j <= limit {
                mark[j] = false;
                j += i;
            }
        }
    }
    ps
}

fn count(lo: i64, hi: i64, ps: &[i64]) -> i64 {
    let seg: i64 = 262144;
    let mut mark = vec![true; seg as usize];
    let mut found = 0;
    let mut start = lo;
    while start < hi {
        let end = (start + seg).min(hi);
        for m in mark[..(end - start) as usize].iter_mut() {
            *m = true;
        }
        for &p in ps {
            if p * p >= end {
                break;
            }
            let mut j = ((start + p - 1) / p * p).max(p * p);
            while j < end {
                mark[(j - start) as usize] = false;
                j += p;
            }
        }
        for i in 0..(end - start) {
            if mark[i as usize] && start + i >= 2 {
                found += 1;
            }
        }
        start = end;
    }
    found
}

fn main() {
    let n: i64 = std::env::args().nth(1).map(|a| a.parse().unwrap()).unwrap_or_else(|| {
        thread::available_parallelism().map(|p| p.get() as i64).unwrap_or(1)
    });
    let limit: i64 = 200_000_000;
    let ps = Arc::new(small_primes((limit as f64).sqrt() as usize + 1));
    let mut ts = Vec::new();
    for k in 0..n {
        let lo = limit / n * k;
        let hi = if k == n - 1 { limit } else { limit / n * (k + 1) };
        let ps = Arc::clone(&ps);
        ts.push(thread::spawn(move || count(lo, hi, &ps)));
    }
    let total: i64 = ts.into_iter().map(|t| t.join().unwrap()).sum();
    println!("{}", total);
}
