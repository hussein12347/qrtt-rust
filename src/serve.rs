//! Local web server: serves the upstream Quran Recite2Text UI and implements, over HTTP,
//! the same commands the upstream Tauri app exposes (run_align, projects, waveform, ...).
//! The alignment engine is this crate's Rust worker (no Python). Not a Tauri installer.
//!
//! Endpoints
//!   GET  /                 UI (index.html with the Tauri IPC shim injected)
//!   POST /ipc/<command>    JSON args -> JSON result (or {"__error": "..."} with HTTP 500)
//!   GET  /poll?since=N     long-poll for events (align-event etc.)
//!   POST /upload?name=X    raw body -> saved under <home>/uploads, returns the path
//!   GET  /asset?path=P     local audio file with Range support

use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};

use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const SHIM_JS: &str = include_str!("../web/tauri-shim.js");

struct Events {
    q: Mutex<(u64, VecDeque<(u64, Value)>)>,
    cv: Condvar,
}

impl Events {
    fn emit(&self, event: &str, payload: Value) {
        let mut g = self.q.lock().unwrap();
        g.0 += 1;
        let id = g.0;
        g.1.push_back((id, json!({"event": event, "payload": payload})));
        while g.1.len() > 2000 {
            g.1.pop_front();
        }
        self.cv.notify_all();
    }
}

struct Worker {
    child: Child,
    stdin: ChildStdin,
}

struct State {
    home: PathBuf,
    ui_dir: PathBuf,
    data_dir: String,
    /// Per-run bearer token: every data route needs it, so another local process or a
    /// page from another origin cannot drive the engine.
    token: String,
    /// Files the server may touch: the workspace home and the audio dir the user picked.
    roots: Vec<PathBuf>,
    events: Events,
    worker: Mutex<Option<Worker>>,
    current_audio: Mutex<String>,
    ready: Mutex<bool>,
}


const MINI_UI: &str = r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>qrtt - local engine</title>
<style>
 body{font:15px system-ui,sans-serif;max-width:760px;margin:32px auto;padding:0 16px;color:#1b1b1b}
 h1{font-size:20px;margin:0 0 4px} p.sub{color:#666;margin:0 0 20px}
 #drop{border:2px dashed #bbb;border-radius:12px;padding:28px;text-align:center;cursor:pointer}
 #drop.hover{border-color:#2b7;background:#f4fff9} #status{margin:14px 0;color:#555}
 ol{padding-left:22px} li{font-variant-numeric:tabular-nums;margin:2px 0}
 .w{font-size:17px} .t{color:#888;font-size:13px}
</style></head><body>
<h1>Quran Recite2Text - local engine</h1>
<p class="sub">Everything runs on this machine. Pick a recitation (mp3, wav, flac, ogg).</p>
<div id="drop">Drop an audio file here, or click to choose</div>
<input id="file" type="file" accept="audio/*" hidden>
<p id="status">Ready.</p>
<ol id="words"></ol>
<script>
 const TOKEN = "__TOKEN__";
 const drop = document.getElementById('drop'), input = document.getElementById('file');
 const status = document.getElementById('status'), list = document.getElementById('words');
 drop.onclick = () => input.click();
 drop.ondragover = e => { e.preventDefault(); drop.classList.add('hover'); };
 drop.ondragleave = () => drop.classList.remove('hover');
 drop.ondrop = e => { e.preventDefault(); drop.classList.remove('hover'); if (e.dataTransfer.files[0]) run(e.dataTransfer.files[0]); };
 input.onchange = () => { if (input.files[0]) run(input.files[0]); };
 async function run(file) {
   list.innerHTML = ''; status.textContent = 'Transcribing ' + file.name + ' ...';
   const t0 = Date.now();
   try {
     const r = await fetch('/transcribe', { method: 'POST', headers: { 'Content-Type': 'application/octet-stream', 'X-Qrtt-Token': TOKEN }, body: file });
     const j = await r.json();
     if (!j.ok) throw new Error(j.error || ('HTTP ' + r.status));
     const out = j.artifacts['output.json'];
     let n = 0;
     for (const s of out.surahs || []) for (const a of s.ayahs || []) for (const seg of a.segments || []) for (const w of seg.words || []) {
       const li = document.createElement('li');
       li.innerHTML = '<span class="w"></span> <span class="t">' + w.start.toFixed(3) + 's - ' + w.end.toFixed(3) + 's</span>';
       li.querySelector('.w').textContent = w.word;
       list.appendChild(li); n++;
     }
     status.textContent = n + ' words in ' + ((Date.now() - t0) / 1000).toFixed(1) + ' s';
   } catch (e) { status.textContent = 'Failed: ' + e.message; }
 }
</script></body></html>"#;

static ORIGIN: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn origin() -> &'static str {
    ORIGIN.get().map(|s| s.as_str()).unwrap_or("http://127.0.0.1")
}

/// OS-seeded random hex token for this run. Never reused, never written to disk.
fn new_token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut out = String::with_capacity(32);
    for _ in 0..2 {
        let mut h = RandomState::new().build_hasher();
        h.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0),
        );
        out.push_str(&format!("{:016x}", h.finish()));
    }
    out
}

fn canon(p: &Path) -> Option<PathBuf> {
    std::fs::canonicalize(p).ok()
}

/// True when `p` (or the parent of a file that does not exist yet) sits inside one of
/// the allowed roots. This is what stops `/asset?path=/etc/passwd` and `..` escapes.
fn within(roots: &[PathBuf], p: &Path) -> bool {
    let target = match canon(p) {
        Some(c) => c,
        None => match p.parent().and_then(canon) {
            Some(c) => c.join(p.file_name().unwrap_or_default()),
            None => return false,
        },
    };
    roots.iter().any(|r| target.starts_with(r))
}

fn hdr(k: &str, v: &str) -> Header {
    Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap()
}

fn mime(p: &Path) -> &'static str {
    match p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase().as_str() {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript",
        "css" => "text/css",
        "json" | "webmanifest" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "m4a" | "aac" => "audio/mp4",
        "ogg" | "opus" => "audio/ogg",
        "flac" => "audio/flac",
        _ => "application/octet-stream",
    }
}

fn url_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() + 0 && i + 2 <= b.len() - 1 {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_param(url: &str, key: &str) -> Option<String> {
    let q = url.split_once('?')?.1;
    for kv in q.split('&') {
        if let Some((k, v)) = kv.split_once('=') {
            if k == key {
                return Some(url_decode(v));
            }
        }
    }
    None
}

fn sanitize(name: &str) -> String {
    let raw = name.trim();
    let stem = if raw.to_lowercase().ends_with(".qproj") { &raw[..raw.len() - 6] } else { raw };
    let s: String = stem
        .chars()
        .map(|c| if matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' | '\0') { '_' } else { c })
        .collect();
    let s = if s.trim().is_empty() || s.trim() == "." { "project".to_string() } else { s };
    format!("{s}.qproj")
}

fn unique_path(dir: &Path, name: &str) -> PathBuf {
    let mut p = dir.join(name);
    if !p.exists() {
        return p;
    }
    let stem = name.trim_end_matches(".qproj").to_string();
    let mut n = 2;
    loop {
        p = dir.join(format!("{stem} ({n}).qproj"));
        if !p.exists() {
            return p;
        }
        n += 1;
    }
}

fn projects_dir(st: &State) -> PathBuf {
    let d = st.home.join("projects");
    let _ = fs::create_dir_all(&d);
    d
}

fn spawn_worker(st: &Arc<State>) -> Result<(), String> {
    let mut slot = st.worker.lock().unwrap();
    if let Some(w) = slot.as_mut() {
        if matches!(w.child.try_wait(), Ok(None)) {
            return Ok(());
        }
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut child = Command::new(exe)
        .args(["--worker", "--data-dir", &st.data_dir])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn worker: {e}"))?;
    let stdin = child.stdin.take().ok_or("no stdin")?;
    let stdout = child.stdout.take().ok_or("no stdout")?;
    let stderr = child.stderr.take().ok_or("no stderr")?;
    *st.ready.lock().unwrap() = false;
    let st2 = st.clone();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().flatten() {
            if let Some(js) = line.strip_prefix("STATUS:") {
                if let Ok(v) = serde_json::from_str::<Value>(js) {
                    if v.get("step").and_then(|s| s.as_str()) == Some("ready") {
                        *st2.ready.lock().unwrap() = true;
                    }
                    st2.events.emit("align-event", json!({"type": "progress", "data": v}));
                    continue;
                }
            }
            if !line.trim().is_empty() {
                st2.events.emit("align-event", json!({"type": "stderr", "text": line}));
            }
        }
    });
    let st3 = st.clone();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().flatten() {
            let audio = st3.current_audio.lock().unwrap().clone();
            match serde_json::from_str::<Value>(&line) {
                Ok(v) if v.get("error").is_some() => {
                    st3.events.emit(
                        "align-event",
                        json!({"type": "error", "message": v["error"].as_str().unwrap_or("error")}),
                    );
                }
                Ok(v) => {
                    st3.events.emit(
                        "align-event",
                        json!({"type": "complete", "code": 0, "audio_path": audio, "result": v}),
                    );
                }
                Err(e) => {
                    st3.events.emit("align-event", json!({"type": "error", "message": format!("bad worker output: {e}")}));
                }
            }
        }
        st3.events.emit("align-event", json!({"type": "stderr", "text": "alignment worker exited"}));
        *st3.worker.lock().unwrap() = None;
    });
    *slot = Some(Worker { child, stdin });
    Ok(())
}

fn cmd_run_align(st: &Arc<State>, args: &Value) -> Result<Value, String> {
    let req = &args["request"];
    let audio = req["audio_path"].as_str().ok_or("audio_path must be provided.")?.to_string();
    let qiraat = req["qiraat"].as_str().map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()).unwrap_or("hafs".into());
    spawn_worker(st)?;
    *st.current_audio.lock().unwrap() = audio.clone();
    let name = Path::new(&audio).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    st.events.emit("align-event", json!({"type": "start", "audio": name}));
    st.events.emit(
        "align-event",
        json!({"type": "progress", "data": {"stage": "loading", "progress": 6, "message": "Starting Rust alignment engine…"}}),
    );
    let line = json!({"audio_path": audio, "fast": req["fast"].as_bool().unwrap_or(false), "qiraat": qiraat}).to_string() + "\n";
    let mut g = st.worker.lock().unwrap();
    let w = g.as_mut().ok_or("worker not running")?;
    w.stdin.write_all(line.as_bytes()).and_then(|_| w.stdin.flush()).map_err(|e| format!("send job: {e}"))?;
    Ok(Value::Null)
}

fn decode_pcm(path: &str) -> Result<Vec<f32>, String> {
    crate::audio::load_audio_file_with(path, false, "miniaudio")
}

fn handle_ipc(st: &Arc<State>, cmd: &str, args: Value) -> Result<Value, String> {
    match cmd {
        "plugin:app|version" | "plugin:app|name" => Ok(json!("1.1.0-rust")),
        c if c.starts_with("plugin:window|") || c.starts_with("plugin:webview|") => Ok(Value::Null),
        "get_app_version" => Ok(json!("1.1.0-rust")),
        "is_engine_installed" => Ok(json!(Path::new(&format!("{}/onnx/zipformer_p_arabic_v3.int8.onnx", st.data_dir)).exists())),
        "get_engine_status" | "ensure_engine" => Ok(json!({
            "ready": true, "installing": false, "progress": 100, "python": "none (Rust engine)",
            "message": "Rust alignment engine ready", "error": "", "missing_items": []
        })),
        "warm_align" => spawn_worker(st).map(|_| Value::Null),
        "run_align" => cmd_run_align(st, &args),
        "stop_align" => {
            if let Some(mut w) = st.worker.lock().unwrap().take() {
                let _ = w.child.kill();
            }
            Ok(Value::Null)
        }
        "events_last" => Ok(json!(st.events.q.lock().unwrap().0)),
        "dialog_save_path" => {
            let n = args["name"].as_str().unwrap_or("export.json");
            let safe: String = n.chars().map(|c| if c.is_alphanumeric() || matches!(c, '.' | '-' | '_' | ' ') { c } else { '_' }).collect();
            let d = st.home.join("exports");
            let _ = fs::create_dir_all(&d);
            Ok(json!(d.join(safe).to_string_lossy()))
        }
        "audio_timestamp_stretch_ms" => Ok(json!(0)),
        "normalize_audio_timestamps" => Ok(json!(null)),
        "get_duration" => {
            let p = args["filePath"].as_str().or(args["file_path"].as_str()).unwrap_or("");
            if !p.is_empty() && !within(&st.roots, Path::new(p)) {
                return Err("path outside the allowed workspace".into());
            }
            if !Path::new(p).exists() {
                return Ok(json!(-1));
            }
            let pcm = decode_pcm(p)?;
            Ok(json!((pcm.len() as f64 / 16000.0 * 1000.0).round() as i64))
        }
        "get_audio_waveform" => {
            let p = args["filePath"].as_str().or(args["file_path"].as_str()).ok_or("filePath required")?;
            if !within(&st.roots, Path::new(p)) {
                return Err("path outside the allowed workspace".into());
            }
            if !Path::new(p).exists() {
                return Err(format!("Audio file not found: {p}"));
            }
            let pcm = decode_pcm(p)?;
            // 200 peaks per second (80 samples at 16 kHz), as upstream does at 8 kHz.
            let peaks: Vec<f32> = pcm.chunks(80).map(|c| c.iter().fold(0f32, |m, x| m.max(x.abs()))).collect();
            Ok(json!(peaks))
        }
        "list_projects" => {
            let dir = projects_dir(st);
            let mut items: Vec<(std::time::SystemTime, Value)> = Vec::new();
            for e in fs::read_dir(&dir).map_err(|e| e.to_string())?.flatten() {
                let p = e.path();
                if p.extension().map(|x| x == "qproj").unwrap_or(false) {
                    if let Ok(txt) = fs::read_to_string(&p) {
                        if let Ok(mut d) = serde_json::from_str::<Value>(&txt) {
                            let fname = p.file_name().unwrap().to_string_lossy().into_owned();
                            let mt = fs::metadata(&p).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
                            if let Some(o) = d.as_object_mut() {
                                o.insert("file_name".into(), json!(fname.clone()));
                                let pn = o.get("project_name").and_then(|v| v.as_str()).unwrap_or("");
                                if pn.is_empty() || pn == "." {
                                    let derived = o
                                        .get("surahs")
                                        .and_then(|s| s.as_array())
                                        .and_then(|a| a.first())
                                        .and_then(|s0| s0.get("surah_name_arabic").or_else(|| s0.get("surah_name_english")))
                                        .and_then(|v| v.as_str())
                                        .map(|s| s.to_string())
                                        .unwrap_or_else(|| fname.trim_end_matches(".qproj").to_string());
                                    o.insert("project_name".into(), json!(derived));
                                }
                            }
                            items.push((mt, d));
                        }
                    }
                }
            }
            items.sort_by(|a, b| b.0.cmp(&a.0));
            Ok(json!({"projects": items.into_iter().map(|x| x.1).collect::<Vec<_>>()}))
        }
        "load_project" => {
            let file = args["file"].as_str().ok_or("file required")?;
            let dir = projects_dir(st);
            let mut p = dir.join(sanitize(file));
            if !p.exists() {
                p = dir.join(file);
            }
            if !within(&[dir.clone()], &p) {
                return Err("project path outside the projects folder".into());
            }
            if !p.exists() {
                return Err(format!("Project file not found: {file}"));
            }
            let mut d: Value = serde_json::from_str(&fs::read_to_string(&p).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            if let Some(o) = d.as_object_mut() {
                o.insert("file_name".into(), json!(p.file_name().unwrap().to_string_lossy()));
            }
            Ok(d)
        }
        "save_project" => {
            let r = &args["request"];
            let name = sanitize(r["file"].as_str().ok_or("file required")?);
            let dest = projects_dir(st).join(&name);
            let mut d = r["data"].clone();
            if let Some(o) = d.as_object_mut() {
                o.insert("file_name".into(), json!(name));
            }
            let tmp = dest.with_extension("part");
            fs::write(&tmp, serde_json::to_string_pretty(&d).unwrap()).map_err(|e| e.to_string())?;
            fs::rename(&tmp, &dest).map_err(|e| e.to_string())?;
            Ok(Value::Null)
        }
        "create_project" => {
            let r = &args["request"];
            let rn = r["name"].as_str().unwrap_or("");
            let dest = unique_path(&projects_dir(st), &sanitize(rn));
            let fname = dest.file_name().unwrap().to_string_lossy().into_owned();
            let clean = if rn.trim().is_empty() || rn.trim() == "." { fname.trim_end_matches(".qproj").to_string() } else { rn.trim().to_string() };
            let mut d = r["data"].clone();
            if let Some(o) = d.as_object_mut() {
                o.insert("file_name".into(), json!(fname.clone()));
                o.insert("project_name".into(), json!(clean));
            }
            fs::write(&dest, serde_json::to_string_pretty(&d).unwrap()).map_err(|e| e.to_string())?;
            Ok(json!({"file": fname, "file_name": fname, "path": dest.to_string_lossy()}))
        }
        "delete_project" => {
            let f = args["request"]["file"].as_str().ok_or("file required")?;
            let dir = projects_dir(st);
            for p in [dir.join(sanitize(f)), dir.join(f)] {
                if !within(&[dir.clone()], &p) {
                    return Err("refusing to delete outside the projects folder".into());
                }
                if p.is_file() {
                    fs::remove_file(&p).map_err(|e| e.to_string())?;
                    break;
                }
            }
            Ok(Value::Null)
        }
        "duplicate_project" => {
            let f = args["request"]["file"].as_str().ok_or("file required")?;
            let dir = projects_dir(st);
            let mut src = dir.join(sanitize(f));
            if !src.exists() {
                src = dir.join(f);
            }
            if !src.exists() {
                return Err(format!("Project not found: {f}"));
            }
            let stem = src.file_stem().unwrap().to_string_lossy().into_owned();
            let dest = unique_path(&dir, &format!("{stem} Copy.qproj"));
            let dn = dest.file_name().unwrap().to_string_lossy().into_owned();
            let mut d: Value = serde_json::from_str(&fs::read_to_string(&src).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            if let Some(o) = d.as_object_mut() {
                o.insert("file_name".into(), json!(dn.clone()));
                o.insert("project_name".into(), json!(dn.trim_end_matches(".qproj")));
            }
            fs::write(&dest, serde_json::to_string_pretty(&d).unwrap()).map_err(|e| e.to_string())?;
            Ok(json!({"file": dn}))
        }
        "scan_audio_dir" => {
            let dir = PathBuf::from(args["request"]["dir_path"].as_str().ok_or("dir_path required")?);
            if !within(&st.roots, &dir) {
                return Err("directory outside the allowed workspace".into());
            }
            if !dir.is_dir() {
                return Err(format!("Directory not found: {}", dir.display()));
            }
            let exts = ["mp3", "wav", "m4a", "ogg", "flac", "aac", "opus"];
            let mut files = Vec::new();
            fn walk(d: &Path, base: &Path, exts: &[&str], out: &mut Vec<Value>) {
                let Ok(rd) = fs::read_dir(d) else { return };
                let mut v: Vec<_> = rd.flatten().collect();
                v.sort_by_key(|e| e.file_name());
                for e in v {
                    let p = e.path();
                    if p.is_dir() {
                        walk(&p, base, exts, out);
                    } else if p.extension().map(|x| exts.contains(&x.to_string_lossy().to_lowercase().as_str())).unwrap_or(false) {
                        let size = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                        out.push(json!({"name": p.file_name().unwrap().to_string_lossy(),
                            "rel_path": p.strip_prefix(base).unwrap().to_string_lossy().replace('\\', "/"),
                            "path": p.to_string_lossy().replace('\\', "/"), "size": size}));
                    }
                }
            }
            walk(&dir, &dir, &exts, &mut files);
            Ok(json!({"directory": dir.to_string_lossy(), "total_files": files.len(), "audio_files": files}))
        }
        "read_text_file" => {
            let p = args["request"]["path"].as_str().ok_or("path required")?;
            if !within(&st.roots, Path::new(p)) {
                return Err("path outside the allowed workspace".into());
            }
            fs::read_to_string(p).map(Value::from).map_err(|e| format!("Failed to read file: {e}"))
        }
        "save_file_to_path" => {
            let r = &args["request"];
            let p = PathBuf::from(r["path"].as_str().ok_or("path required")?);
            if !within(&st.roots, &p) {
                return Err("path outside the allowed workspace".into());
            }
            if let Some(par) = p.parent() {
                let _ = fs::create_dir_all(par);
            }
            fs::write(&p, r["content"].as_str().unwrap_or("")).map(|_| Value::Null).map_err(|e| e.to_string())
        }
        "get_file_sizes" => {
            let v: Vec<Value> = args["paths"]
                .as_array()
                .map(|a| a.iter().map(|p| p.as_str().filter(|s| within(&st.roots, Path::new(s.trim()))).and_then(|s| fs::metadata(s.trim()).ok()).filter(|m| m.is_file()).map(|m| json!(m.len())).unwrap_or(Value::Null)).collect())
                .unwrap_or_default();
            Ok(Value::Array(v))
        }
        "reveal_in_explorer" | "plugin:opener|open_url" => Ok(Value::Null),
        "resolve_remote_audio_proxy_url" => Ok(args["url"].clone()),
        other => Err(format!("command not implemented in the Rust server: {other}")),
    }
}

fn respond(req: Request, status: u16, ctype: &str, body: Vec<u8>) {
    let r = Response::from_data(body)
        .with_status_code(StatusCode(status))
        .with_header(hdr("Content-Type", ctype))
        .with_header(hdr("Cache-Control", "no-store"))
        .with_header(hdr("Access-Control-Allow-Origin", origin()))
        .with_header(hdr("Access-Control-Allow-Headers", "Content-Type, X-Qrtt-Token"))
        .with_header(hdr("Access-Control-Allow-Methods", "GET, POST, OPTIONS"));
    let _ = req.respond(r);
}

fn serve_file(req: Request, path: &Path) {
    let Ok(mut f) = fs::File::open(path) else {
        return respond(req, 404, "text/plain", b"not found".to_vec());
    };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let range = req.headers().iter().find(|h| h.field.equiv("Range")).map(|h| h.value.as_str().to_string());
    let (start, end, partial) = match range.as_deref().and_then(|r| r.strip_prefix("bytes=")) {
        Some(r) => {
            let (a, b) = r.split_once('-').unwrap_or(("0", ""));
            let s: u64 = a.parse().unwrap_or(0);
            let e: u64 = b.parse().unwrap_or(len.saturating_sub(1)).min(len.saturating_sub(1));
            (s, e, true)
        }
        None => (0, len.saturating_sub(1), false),
    };
    if len == 0 || start > end {
        return respond(req, 416, "text/plain", b"bad range".to_vec());
    }
    let _ = f.seek(SeekFrom::Start(start));
    let n = end - start + 1;
    let mut buf = vec![0u8; n as usize];
    let _ = f.read_exact(&mut buf);
    let mut r = Response::new(StatusCode(if partial { 206 } else { 200 }), vec![], Cursor::new(buf), Some(n as usize), None)
        .with_header(hdr("Content-Type", mime(path)))
        .with_header(hdr("Accept-Ranges", "bytes"));
    if partial {
        r = r.with_header(hdr("Content-Range", &format!("bytes {start}-{end}/{len}")));
    }
    let _ = req.respond(r);
}

fn handle(st: Arc<State>, mut req: Request) {
    let url = req.url().to_string();
    let path = url.split('?').next().unwrap_or("/").to_string();
    let method = req.method().clone();
    // Only the page we serve may talk to us. A request carrying another Origin is refused.
    let req_origin = req
        .headers()
        .iter()
        .find(|h| h.field.equiv("Origin"))
        .map(|h| h.value.as_str().to_string());
    if let Some(o) = req_origin.as_deref() {
        let ok = o == origin()
            || o == format!("http://localhost:{}", origin().rsplit(':').next().unwrap_or(""));
        if !ok {
            return respond(req, 403, "application/json", br#"{"__error":"cross-origin request refused"}"#.to_vec());
        }
    }
    if method == Method::Options {
        return respond(req, 204, "text/plain", Vec::new());
    }
    // Data routes need the per-run token. /health and the static UI do not.
    let needs_token = path.starts_with("/ipc/")
        || path == "/upload"
        || path == "/poll"
        || path == "/asset"
        || path == "/transcribe";
    if needs_token {
        let hdr_tok = req
            .headers()
            .iter()
            .find(|h| h.field.equiv("X-Qrtt-Token"))
            .map(|h| h.value.as_str().to_string());
        let query_tok = query_param(&url, "t");
        let ok = hdr_tok.as_deref() == Some(st.token.as_str())
            || query_tok.as_deref() == Some(st.token.as_str());
        if !ok {
            return respond(req, 401, "application/json", br#"{"__error":"missing or wrong X-Qrtt-Token"}"#.to_vec());
        }
    }
    if path == "/health" {
        return respond(req, 200, "application/json", serde_json::to_vec(&json!({"ok": true, "version": "0.1.0"})).unwrap());
    }
    if method == Method::Post && path == "/transcribe" {
        let qiraat = query_param(&url, "qiraat").unwrap_or_else(|| "hafs".to_string());
        let blank_penalty: f32 = query_param(&url, "blank_penalty").and_then(|v| v.parse().ok()).unwrap_or(4.0);
        let is_pcm = query_param(&url, "pcm").map(|v| v == "1" || v == "true").unwrap_or(false);
        let mut body = Vec::new();
        let _ = req.as_reader().read_to_end(&mut body);
        let audio = if is_pcm {
            body.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<f32>>()
        } else {
            match crate::audio::decode_bytes(&body) {
                Ok(a) => a,
                Err(e) => return respond(req, 400, "application/json", serde_json::to_vec(&json!({"ok": false, "error": e})).unwrap()),
            }
        };
        let cfg = crate::pipeline::Config {
            audio_path: String::new(),
            pcm_in: String::new(),
            data_dir: st.data_dir.clone(),
            export_dir: String::new(),
            model: format!("{}/onnx/silero_vad_half.onnx", st.data_dir),
            zip_model: format!("{}/onnx/zipformer_p_arabic_v3.int8.onnx", st.data_dir),
            tokens_path: format!("{}/onnx/tokens.txt", st.data_dir),
            decoder: String::from("miniaudio"),
            blank_penalty,
            qiraat,
            progress: false,
            enable_letters: true,
        };
        let out = match crate::pipeline::run_audio(&audio, &cfg) {
            Ok(arts) => {
                let mut m = serde_json::Map::new();
                for (name, doc) in arts { m.insert(name, doc); }
                json!({"ok": true, "artifacts": m})
            }
            Err(e) => json!({"ok": false, "error": e}),
        };
        return respond(req, 200, "application/json", serde_json::to_vec(&out).unwrap());
    }
    if method == Method::Post && path.starts_with("/ipc/") {
        let cmd = url_decode(path.trim_start_matches("/ipc/"));
        let mut body = String::new();
        let _ = req.as_reader().read_to_string(&mut body);
        let args: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
        return match handle_ipc(&st, &cmd, args) {
            Ok(v) => respond(req, 200, "application/json", serde_json::to_vec(&v).unwrap()),
            Err(e) => respond(req, 500, "application/json", serde_json::to_vec(&json!({"__error": e})).unwrap()),
        };
    }
    if method == Method::Post && path == "/upload" {
        let name = query_param(&url, "name").unwrap_or("upload.bin".into());
        let safe: String = name.chars().map(|c| if c.is_alphanumeric() || matches!(c, '.' | '-' | '_' | ' ') { c } else { '_' }).collect();
        let dir = st.home.join("uploads");
        let _ = fs::create_dir_all(&dir);
        let dest = dir.join(&safe);
        let mut data = Vec::new();
        let _ = req.as_reader().read_to_end(&mut data);
        return match fs::write(&dest, &data) {
            Ok(_) => respond(req, 200, "application/json", serde_json::to_vec(&json!({"path": dest.to_string_lossy()})).unwrap()),
            Err(e) => respond(req, 500, "application/json", serde_json::to_vec(&json!({"__error": e.to_string()})).unwrap()),
        };
    }
    if path == "/poll" {
        let since: u64 = query_param(&url, "since").and_then(|s| s.parse().ok()).unwrap_or(0);
        let mut g = st.events.q.lock().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(25);
        loop {
            let items: Vec<Value> = g.1.iter().filter(|(id, _)| *id > since).map(|(id, v)| {
                let mut v = v.clone();
                v["id"] = json!(id);
                v
            }).collect();
            if !items.is_empty() || std::time::Instant::now() >= deadline {
                let last = g.0;
                drop(g);
                return respond(req, 200, "application/json", serde_json::to_vec(&json!({"last": last, "events": items})).unwrap());
            }
            let (ng, _) = st.events.cv.wait_timeout(g, std::time::Duration::from_secs(5)).unwrap();
            g = ng;
        }
    }
    if path == "/asset" {
        if let Some(p) = query_param(&url, "path") {
            if !within(&st.roots, Path::new(&p)) {
                return respond(req, 403, "application/json", br#"{"__error":"path outside the allowed workspace"}"#.to_vec());
            }
            return serve_file(req, Path::new(&p));
        }
        return respond(req, 400, "text/plain", b"path required".to_vec());
    }
    // Static UI
    let rel = if path == "/" { "index.html".to_string() } else { path.trim_start_matches('/').to_string() };
    if rel.contains("..") {
        return respond(req, 400, "text/plain", b"bad path".to_vec());
    }
    // No UI folder: serve the built-in page so the engine is usable out of the box.
    if st.ui_dir.as_os_str().is_empty() || !st.ui_dir.join("index.html").is_file() {
        if rel == "index.html" {
            let html = MINI_UI.replace("__TOKEN__", &st.token);
            return respond(req, 200, "text/html; charset=utf-8", html.into_bytes());
        }
        return respond(req, 404, "text/plain", b"not found".to_vec());
    }
    let mut fp = st.ui_dir.join(&rel);
    if !fp.is_file() {
        fp = st.ui_dir.join("index.html");
    }
    if fp.file_name().map(|n| n == "index.html").unwrap_or(false) {
        let html = fs::read_to_string(&fp).unwrap_or_default();
        let inject = format!("<script>window.__QRTT_TOKEN__={:?};{}</script>", st.token, SHIM_JS);
        let html = match html.find("<script") {
            Some(i) => format!("{}{}{}", &html[..i], inject, &html[i..]),
            None => format!("{inject}{html}"),
        };
        return respond(req, 200, "text/html; charset=utf-8", html.into_bytes());
    }
    serve_file(req, &fp);
}

pub fn run(data_dir: &str, ui_dir: &str, port: u16, home: &str) -> i32 {
    run_with_audio_dir(data_dir, ui_dir, port, home, "")
}

pub fn run_with_audio_dir(data_dir: &str, ui_dir: &str, port: u16, home: &str, audio_dir: &str) -> i32 {
    let _ = fs::create_dir_all(home);
    let _ = ORIGIN.set(format!("http://127.0.0.1:{port}"));
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(c) = canon(Path::new(home)) {
        roots.push(c);
    }
    if !audio_dir.is_empty() {
        if let Some(c) = canon(Path::new(audio_dir)) {
            roots.push(c);
        }
    }
    let st = Arc::new(State {
        home: PathBuf::from(home),
        ui_dir: PathBuf::from(ui_dir),
        data_dir: data_dir.to_string(),
        token: new_token(),
        roots,
        events: Events { q: Mutex::new((0, VecDeque::new())), cv: Condvar::new() },
        worker: Mutex::new(None),
        current_audio: Mutex::new(String::new()),
        ready: Mutex::new(false),
    });
    let server = match Server::http(format!("127.0.0.1:{port}")) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cannot listen on 127.0.0.1:{port}: {e}");
            return 1;
        }
    };
    println!("Quran Recite2Text (Rust engine) -> http://127.0.0.1:{port}/   data={data_dir} home={home}");
    for req in server.incoming_requests() {
        let st = st.clone();
        std::thread::spawn(move || handle(st, req));
    }
    0
}
