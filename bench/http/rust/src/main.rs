// The tokio side of bench/http: one task per connection on tokio's runtime, requests parsed with httparse (headers
// read in full, as std.http does), GET /hello answered with "hello\n". Arguments: port, worker threads (1 runs
// tokio's current-thread runtime, the way a Neuralese process runs its tasks).
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const HELLO: &[u8] = b"HTTP/1.1 200 OK\r\ncontent-type: text/plain; charset=utf-8\r\ncontent-length: 6\r\nconnection: keep-alive\r\n\r\nhello\n";
const BYE: &[u8] = b"HTTP/1.1 200 OK\r\ncontent-type: text/plain; charset=utf-8\r\ncontent-length: 6\r\nconnection: close\r\n\r\nhello\n";
const MISSING: &[u8] = b"HTTP/1.1 404 Not Found\r\ncontent-length: 10\r\nconnection: keep-alive\r\n\r\nnot found\n";

async fn connection(mut s: TcpStream) {
    s.set_nodelay(true).ok();
    let mut buf: Vec<u8> = Vec::new();
    let mut out: Vec<u8> = Vec::new();
    loop {
        buf.reserve(4096);
        match s.read_buf(&mut buf).await {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        let mut close = false;
        loop {
            let mut headers = [httparse::EMPTY_HEADER; 64];
            let mut req = httparse::Request::new(&mut headers);
            match req.parse(&buf) {
                Ok(httparse::Status::Complete(len)) => {
                    let mut body = 0usize;
                    for h in req.headers.iter() {
                        if h.name.eq_ignore_ascii_case("connection") && h.value.eq_ignore_ascii_case(b"close") {
                            close = true;
                        }
                        if h.name.eq_ignore_ascii_case("content-length") {
                            body = std::str::from_utf8(h.value).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
                        }
                    }
                    if buf.len() < len + body {
                        break;
                    }
                    let hit = req.path == Some("/hello");
                    out.extend_from_slice(if !hit { MISSING } else if close { BYE } else { HELLO });
                    buf.drain(..len + body);
                    if close {
                        break;
                    }
                }
                Ok(httparse::Status::Partial) => break,
                Err(_) => return,
            }
        }
        if !out.is_empty() {
            if s.write_all(&out).await.is_err() {
                return;
            }
            out.clear();
        }
        if close {
            return;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let port: u16 = args[1].parse().unwrap();
    let threads: usize = args.get(2).map(|a| a.parse().unwrap()).unwrap_or(1);
    let rt = if threads == 1 {
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap()
    } else {
        tokio::runtime::Builder::new_multi_thread().worker_threads(threads).enable_all().build().unwrap()
    };
    rt.block_on(async move {
        let l = TcpListener::bind(("0.0.0.0", port)).await.unwrap();
        loop {
            if let Ok((s, _)) = l.accept().await {
                tokio::spawn(connection(s));
            }
        }
    });
}
