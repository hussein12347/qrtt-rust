//! Command line entry point, ported from run.py.
//!
//! Runs the transcription pipeline for one audio file and writes the canonical
//! JSON artifacts into `--export-dir`. Use `--worker` for the persistent
//! JSON-lines server mode the desktop app talks to.

use qrtt_vad::pipeline::{self, Config};
use qrtt_vad::serve;
use qrtt_vad::worker;

fn usage() -> ! {
    eprintln!(
        "usage: qrtt_vad --audio <file> --export-dir <dir> [options]\n\
         \n\
         options:\n\
           --data-dir <dir>        model and reference data (default /tmp/qrtt/data)\n\
           --model <file>          silero vad model\n\
           --zip-model <file>      zipformer ctc model\n\
           --tokens <file>         ctc tokens table\n\
           --decoder <name>        miniaudio (default) or ffmpeg\n\
           --qiraat <name>         hafs (default) or a supported variant\n\
           --letters               include per-letter Uthmani timings (default)\n\
           --no-letters            omit per-letter Uthmani timings\n\
           --blank-penalty <f32>   ctc blank penalty (default 4.0)\n\
           --pcm-in <file>         raw little-endian f32 mono 16 kHz samples instead of --audio\n\
           --progress              emit JSON progress lines on stdout\n\
           --worker                persistent worker mode on stdin/stdout\n\
           --serve                 HTTP server on 127.0.0.1 for web and app clients\n\
           --port <n>              server port (default 8787)\n\
           --ui-dir <dir>          editor UI to serve at / (with the Tauri IPC shim)\n\
           --home <dir>            where the server keeps projects, uploads and exports\n\
           --audio-dir <dir>       extra folder the server may read audio from\n"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut cfg = Config {
        audio_path: String::new(),
        pcm_in: String::new(),
        data_dir: String::from("/tmp/qrtt/data"),
        export_dir: String::new(),
        model: String::from("/tmp/qrtt/data/onnx/silero_vad_half.onnx"),
        zip_model: String::from("/tmp/qrtt/data/onnx/zipformer_p_arabic_v3.int8.onnx"),
        tokens_path: String::from("/tmp/qrtt/data/onnx/tokens.txt"),
        decoder: String::from("miniaudio"),
        blank_penalty: 4.0,
        qiraat: String::from("hafs"),
        progress: false,
        enable_letters: true,
    };
    let mut worker_mode = false;
    let mut serve_mode = false;
    let mut port: u16 = 8787;
    let mut ui_dir = String::new();
    let mut home = String::new();
    let mut audio_dir = String::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--audio" => {
                cfg.audio_path = args[i + 1].clone();
                i += 2;
            }
            "--pcm-in" => {
                cfg.pcm_in = args[i + 1].clone();
                i += 2;
            }
            "--export-dir" => {
                cfg.export_dir = args[i + 1].clone();
                i += 2;
            }
            "--data-dir" => {
                cfg.data_dir = args[i + 1].clone();
                i += 2;
            }
            "--model" => {
                cfg.model = args[i + 1].clone();
                i += 2;
            }
            "--zip-model" => {
                cfg.zip_model = args[i + 1].clone();
                i += 2;
            }
            "--tokens" => {
                cfg.tokens_path = args[i + 1].clone();
                i += 2;
            }
            "--decoder" => {
                cfg.decoder = args[i + 1].clone();
                i += 2;
            }
            "--blank-penalty" => {
                cfg.blank_penalty = args[i + 1].parse().unwrap_or(4.0);
                i += 2;
            }
            "--qiraat" => {
                cfg.qiraat = args[i + 1].clone();
                i += 2;
            }
            "--letters" => {
                cfg.enable_letters = true;
                i += 1;
            }
            "--no-letters" => {
                cfg.enable_letters = false;
                i += 1;
            }
            "--progress" => {
                cfg.progress = true;
                i += 1;
            }
            "--worker" => {
                worker_mode = true;
                i += 1;
            }
            "--serve" => {
                serve_mode = true;
                i += 1;
            }
            "--ui-dir" => {
                ui_dir = args[i + 1].clone();
                i += 2;
            }
            "--audio-dir" => {
                audio_dir = args[i + 1].clone();
                i += 2;
            }
            "--home" => {
                home = args[i + 1].clone();
                i += 2;
            }
            "--port" => {
                port = args[i + 1].parse().unwrap_or(8787);
                i += 2;
            }
            other => {
                eprintln!("unknown argument: {other}");
                usage();
            }
        }
    }

    if serve_mode {
        if home.is_empty() {
            home = std::env::var("QRTT_HOME").unwrap_or_else(|_| {
                let mut h = std::env::temp_dir();
                h.push("qrtt-home");
                h.to_string_lossy().into_owned()
            });
        }
        std::process::exit(serve::run_with_audio_dir(&cfg.data_dir, &ui_dir, port, &home, &audio_dir));
    }
    if worker_mode {
        std::process::exit(worker::run(false, &cfg.data_dir));
    }
    if cfg.audio_path.is_empty() && cfg.pcm_in.is_empty() {
        usage();
    }
    if cfg.export_dir.is_empty() {
        eprintln!("--export-dir is required");
        usage();
    }

    if let Err(e) = pipeline::run(&cfg) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
