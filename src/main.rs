//! Command line entry point (mirrors run.py): one recording in, JSON artifacts out.

use qrtt_vad::audio;
use qrtt_vad::export;
use qrtt_vad::pipeline::{Config, Engine};

const USAGE: &str = "usage: qrtt_vad --audio <file> --export-dir <dir> [options]

  --data-dir <dir>       models and reference data (default: data)
  --qiraat <name>        hafs (default), warsh, qaloon, duri, susi, bazzi, qunbul, ...
  --no-letters           omit per-letter Uthmani timings
  --threads <n>          ONNX Runtime threads (default 2)
  --progress             print JSON progress lines
  --pcm-in <file>        raw little-endian f32 mono 16 kHz samples instead of --audio
  --model <file>         Silero VAD model
  --zip-model <file>     zipformer CTC model
  --tokens <file>        CTC token table
  --blank-penalty <x>    CTC blank penalty (default 4.0)";

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1).collect::<Vec<_>>().into_iter();
    let (mut audio_path, mut pcm_in, mut export_dir) = (None, None, None);
    let mut data_dir = String::from("data");
    let mut progress = false;
    let mut settings: Vec<(String, String)> = Vec::new();
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{flag} needs a value\n\n{USAGE}"));
        match flag.as_str() {
            "--audio" => audio_path = Some(value()?),
            "--pcm-in" => pcm_in = Some(value()?),
            "--export-dir" => export_dir = Some(value()?),
            "--data-dir" => data_dir = value()?,
            "--progress" => progress = true,
            "--letters" => settings.push(("letters".into(), "1".into())),
            "--no-letters" => settings.push(("letters".into(), "0".into())),
            "--model" | "--zip-model" | "--tokens" | "--qiraat" | "--blank-penalty" | "--threads" => {
                settings.push((flag[2..].replace('-', "_"), value()?))
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}\n\n{USAGE}")),
        }
    }
    let export_dir = export_dir.ok_or(USAGE)?;
    let mut cfg = Config::new(&data_dir);
    for (key, v) in &settings {
        cfg.set(key, v)?;
    }
    let pcm = match (pcm_in, audio_path) {
        (Some(p), _) => audio::pcm_from_le_bytes(&std::fs::read(&p).map_err(|e| format!("{p}: {e}"))?),
        (None, Some(p)) => audio::load_audio_file(&p)?,
        (None, None) => return Err(USAGE.to_string()),
    };
    let artifacts = Engine::load(cfg)?.run(&pcm, &mut |event| {
        if progress {
            println!("{event}");
        }
    })?;
    export::write_all(&export_dir, &artifacts)?;
    println!("export -> {export_dir} ({} artifacts)", artifacts.len());
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
