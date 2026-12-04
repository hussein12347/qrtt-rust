//! Optional HTTP server, so browsers, Flutter web and the desktop UI can use the
//! engine without linking anything.
//!
//!   qrtt_vad --serve --port 8787 --data-dir ./data
//!
//! Routes:
//!   GET  /health          -> {"ok":true,"version":"0.1.0"}
//!   POST /transcribe      body: audio bytes (mp3/wav/flac/ogg) or raw f32le mono 16 kHz
//!                         query: qiraat=hafs, blank_penalty=4.0, pcm=1
//!                         -> {"ok":true,"artifacts":{...}}
//!
//! The server is single-process and serialises jobs; it is meant for a local app, not
//! for public hosting. CORS is open so a page served from anywhere on the machine can
//! call it.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

use crate::pipeline::{self, Config};

fn response(stream: &mut TcpStream, code: &str, body: &str) {
    let head = format!(
        "HTTP/1.1 {code}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n",
        body.as_bytes().len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn query_param(query: &str, key: &str) -> Option<String> {
    for part in query.split('&') {
        let mut it = part.splitn(2, '=');
        if it.next() == Some(key) {
            return it.next().map(|v| v.replace("%20", " "));
        }
    }
    None
}

fn base_config(data_dir: &str, qiraat: &str, blank_penalty: f32) -> Config {
    Config {
        audio_path: String::new(),
        pcm_in: String::new(),
        data_dir: data_dir.to_string(),
        export_dir: String::new(),
        model: format!("{data_dir}/onnx/silero_vad_half.onnx"),
        zip_model: format!("{data_dir}/onnx/zipformer_p_arabic_v3.int8.onnx"),
        tokens_path: format!("{data_dir}/onnx/tokens.txt"),
        decoder: String::from("miniaudio"),
        blank_penalty: if blank_penalty > 0.0 { blank_penalty } else { 4.0 },
        qiraat: qiraat.to_string(),
        progress: false,
    }
}

fn handle(mut stream: TcpStream, data_dir: &str) {
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 65536];
    // Read until the header block is complete.
    let header_end = loop {
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => return,
        }
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p + 4;
        }
        if buf.len() > 1 << 20 {
            response(&mut stream, "431 Request Header Fields Too Large", "{\"ok\":false,\"error\":\"headers too large\"}");
            return;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or("").to_string();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.clone(), String::new()),
    };
    let mut content_length = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    if method == "OPTIONS" {
        response(&mut stream, "204 No Content", "");
        return;
    }
    if method == "GET" && path == "/health" {
        response(&mut stream, "200 OK", "{\"ok\":true,\"version\":\"0.1.0\"}");
        return;
    }
    if method != "POST" || path != "/transcribe" {
        response(&mut stream, "404 Not Found", "{\"ok\":false,\"error\":\"not found\"}");
        return;
    }

    // Body.
    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(_) => break,
        }
    }
    body.truncate(content_length);
    if body.is_empty() {
        response(&mut stream, "400 Bad Request", "{\"ok\":false,\"error\":\"empty body\"}");
        return;
    }

    let qiraat = query_param(&query, "qiraat").unwrap_or_else(|| "hafs".to_string());
    let blank_penalty: f32 = query_param(&query, "blank_penalty")
        .and_then(|v| v.parse().ok())
        .unwrap_or(4.0);
    let is_pcm = query_param(&query, "pcm").map(|v| v == "1" || v == "true").unwrap_or(false);
    let cfg = base_config(data_dir, &qiraat, blank_penalty);

    let audio = if is_pcm {
        body.chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect::<Vec<f32>>()
    } else {
        match crate::audio::decode_bytes(&body) {
            Ok(a) => a,
            Err(e) => {
                let msg = serde_json::json!({"ok": false, "error": e}).to_string();
                response(&mut stream, "400 Bad Request", &msg);
                return;
            }
        }
    };

    let body_out = match pipeline::run_audio(&audio, &cfg) {
        Ok(arts) => {
            let mut m = serde_json::Map::new();
            for (name, doc) in arts {
                m.insert(name, doc);
            }
            serde_json::json!({ "ok": true, "artifacts": m }).to_string()
        }
        Err(e) => serde_json::json!({ "ok": false, "error": e }).to_string(),
    };
    response(&mut stream, "200 OK", &body_out);
}

/// Runs the server until the process is stopped. `port` 0 picks a free port.
pub fn run(port: u16, data_dir: &str) -> Result<(), String> {
    let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("bind: {e}"))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    println!("listening on http://{addr}");
    let data_dir = data_dir.to_string();
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let d = data_dir.clone();
                std::thread::spawn(move || handle(stream, &d));
            }
            Err(_) => continue,
        }
    }
    Ok(())
}
