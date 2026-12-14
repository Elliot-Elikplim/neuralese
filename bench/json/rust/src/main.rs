// std.json benchmark, Rust side: serde_json, both as an untyped serde_json::Value tree (the same kind of document
// std.json, Python and Node build) and with a typed struct that serde derives code for.
// Usage: json-bench N [typed]
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Instant;

#[derive(Serialize, Deserialize)]
struct Record {
    id: i64,
    name: String,
    price: f64,
    active: bool,
    tags: Vec<Option<String>>,
}

fn best<F: FnMut() -> (f64, f64, usize)>(mut f: F) -> (f64, f64, usize) {
    let (mut w, mut r, mut size) = (f64::MAX, f64::MAX, 0);
    for _ in 0..5 {
        let (a, b, s) = f();
        w = w.min(a);
        r = r.min(b);
        size = s;
    }
    (w, r, size)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: i64 = args[1].parse().unwrap();
    let typed = args.get(2).map(|s| s == "typed").unwrap_or(false);
    let (w, r, size) = if typed {
        let doc: Vec<Record> = (0..n)
            .map(|i| Record {
                id: i,
                name: format!("item {}", i),
                price: i as f64 * 1.5 + 0.25,
                active: i % 2 == 0,
                tags: vec![Some("red".into()), Some("large".into()), None],
            })
            .collect();
        best(|| {
            let t0 = Instant::now();
            let text = serde_json::to_string(&doc).unwrap();
            let t1 = Instant::now();
            let back: Vec<Record> = serde_json::from_str(&text).unwrap();
            let t2 = Instant::now();
            assert_eq!(back.len() as i64, n);
            ((t1 - t0).as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3, text.len())
        })
    } else {
        let doc = Value::Array(
            (0..n)
                .map(|i| {
                    json!({"id": i, "name": format!("item {}", i), "price": i as f64 * 1.5 + 0.25,
                           "active": i % 2 == 0, "tags": ["red", "large", null]})
                })
                .collect(),
        );
        best(|| {
            let t0 = Instant::now();
            let text = serde_json::to_string(&doc).unwrap();
            let t1 = Instant::now();
            let back: Value = serde_json::from_str(&text).unwrap();
            let t2 = Instant::now();
            assert_eq!(back.as_array().unwrap().len() as i64, n);
            ((t1 - t0).as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3, text.len())
        })
    };
    println!("{} {} {}", w, r, size);
}
