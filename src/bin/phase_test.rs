//! Runs one phase on saved inputs, for tests/parity.
//! Tests each of the 7 pipeline phases in isolation against Python's exact inputs/outputs.

use std::collections::HashMap;
use std::fs;
use serde_json::{json, Value};

use qrtt_vad::config::{self, Assembly, GlobalPhoneme};
use qrtt_vad::{audio, dephonemizer, export, minimal_export, np, pipeline, quran_phonetizer, transcriber, vad};

fn read_f32_bin(path: &str) -> Vec<f32> {
    audio::pcm_from_le_bytes(&fs::read(path).expect("read f32 bin"))
}

fn write_f32_bin(path: &str, data: &[f32]) {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).expect("write f32 bin");
}

fn read_json(path: &str) -> Value {
    let s = fs::read_to_string(path).expect("read json");
    serde_json::from_str(&s).expect("parse json")
}

fn write_json(path: &str, v: &Value) {
    fs::write(path, serde_json::to_string_pretty(v).expect("ser json")).expect("write json");
}

fn load_token2id(path: &str) -> HashMap<String, i32> {
    transcriber::token_to_id(&transcriber::parse_tokens_str(&fs::read_to_string(path).expect("tokens.txt")))
}

fn load_verses(data_dir: &str) -> serde_json::Map<String, Value> {
    pipeline::Reference::load(data_dir).expect("reference data").verses
}

fn phoneme_json(phonemes: &[GlobalPhoneme]) -> Vec<Value> {
    phonemes
        .iter()
        .map(|p| {
            json!({
                "phoneme": p.phoneme, "start": p.start, "end": p.end,
                "confidence": p.confidence, "start_frame": p.start_frame,
                "end_frame": p.end_frame, "peak_frame": p.peak_frame,
                "peak_timestamp": p.peak_timestamp, "is_recovered": p.is_recovered,
            })
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: phase_test <phase1|phase2|phase3|phase4|phase5|phase6|phase7|phonetize> ...");
        std::process::exit(2);
    }
    match args[1].as_str() {
        "fbank" => {
            // fbank <pcm.f32> <out_fb.f32>
            let pcm = read_f32_bin(&args[2]);
            let fb = transcriber::compute(&pcm);
            write_f32_bin(&args[3], &fb);
            println!("fbank ok: {} frames", fb.len() / transcriber::NUM_BINS);
        }
        "phase1" => {
            // phase1 <audio_path> <out_pcm.f32>
            let pcm = audio::load_audio_file(&args[2]).expect("phase1 decode");
            write_f32_bin(&args[3], &pcm);
            println!("phase1 ok: {} samples", pcm.len());
        }
        "phase2" => {
            // phase2 <pcm.f32> <silero.onnx> <out.json>
            let pcm = read_f32_bin(&args[2]);
            let env = pipeline::ort_env().expect("ort env");
            let mut sess = vad::Silero::new(&args[3], 1, env).expect("silero");
            let f = vad::features(&pcm);
            let probs = vad::speech_probs(&f, &mut sess).expect("silero run");
            let res = vad::segment(&pcm, &f, &probs).expect("vad");
            let segs: Vec<Value> = res
                .segments
                .iter()
                .map(|s| {
                    json!({
                        "segment_id": s.segment_id,
                        "raw_start": s.raw_start,
                        "raw_end": s.raw_end,
                        "padded_start": s.padded_start,
                        "padded_end": s.padded_end,
                        "start_sample": s.start_sample,
                        "end_sample": s.end_sample,
                    })
                })
                .collect();
            let pauses: Vec<Value> = res
                .pauses
                .iter()
                .map(|p| {
                    json!({
                        "start": p.start,
                        "end": p.end,
                        "duration": p.duration,
                        "type": p.pause_type,
                        "cut_point": p.cut_point,
                        "min_energy_db": p.min_energy_db.map(|e| np::round_dec(e, 1)),
                    })
                })
                .collect();
            write_json(
                &args[4],
                &json!({
                    "noise_floor_db": res.noise_floor,
                    "silence_threshold_db": res.silence_threshold,
                    "segments": segs,
                    "pauses": pauses,
                    "cut_points": res.cut_points,
                }),
            );
            println!("phase2 ok: {} segs, {} pauses", res.segments.len(), res.pauses.len());
        }
        "phase3" => {
            // phase3 <pcm.f32> <segments.json> <zip_model> <tokens> <out.json> <out_lp.f32>
            let pcm = read_f32_bin(&args[2]);
            let dur = pcm.len() as f64 / vad::SR as f64;
            let seg_json = read_json(&args[3]);
            let segments: Vec<vad::Segment> = seg_json
                .as_array()
                .expect("segments array")
                .iter()
                .map(|s| vad::Segment {
                    segment_id: s["segment_id"].as_u64().unwrap() as usize,
                    raw_start: s["raw_start"].as_f64().unwrap(),
                    raw_end: s["raw_end"].as_f64().unwrap(),
                    padded_start: s["padded_start"].as_f64().unwrap(),
                    padded_end: s["padded_end"].as_f64().unwrap(),
                    start_sample: s["start_sample"].as_u64().unwrap() as usize,
                    end_sample: s["end_sample"].as_u64().unwrap() as usize,
                })
                .collect();
            let fb = transcriber::compute(&pcm);
            let env = pipeline::ort_env().expect("ort env");
            let mut c = transcriber::Ctc::new(&args[4], &args[5], 1, env).expect("ctc");
            let all_results: Vec<_> = segments
                .iter()
                .map(|seg| c.transcribe(pipeline::segment_features(&fb, seg)).expect("transcribe seg"))
                .collect();
            let mut asm = config::assemble(dur, &segments, &all_results);
            let pre_rec = phoneme_json(&asm.phonemes);
            let rec = pipeline::recover(&pcm, dur, &mut asm, &mut c).expect("recovery");
            let post_rec = phoneme_json(&asm.phonemes);
            write_f32_bin(&args[7], &asm.logprobs);
            write_json(
                &args[6],
                &json!({
                    "total_frames": asm.total_frames,
                    "vocab": asm.vocab,
                    "raw_phonemes": pre_rec,
                    "recovered_phonemes": post_rec,
                    "recovery_events_count": rec.events.len(),
                    "recovered_phonemes_count": rec.recovered_phonemes,
                    "scanned_gaps_count": rec.scanned_gaps,
                }),
            );
            println!("phase3 ok: {} raw, {} post-rec", pre_rec.len(), post_rec.len());
        }
        "phase4" => {
            // phase4 <pcm.f32> <pauses.json> <phonemes.json> <lp.f32> <vocab> <total_frames> <tokens> <out.json>
            let pcm = read_f32_bin(&args[2]);
            let dur = pcm.len() as f64 / vad::SR as f64;
            let pauses: Vec<vad::Pause> = read_json(&args[3])
                .as_array()
                .unwrap()
                .iter()
                .map(|p| vad::Pause {
                    start: p["start"].as_f64().unwrap(),
                    end: p["end"].as_f64().unwrap(),
                    duration: 0.0,
                    pause_type: String::new(),
                    min_energy_db: None,
                    cut_point: None,
                })
                .collect();
            let phonemes: Vec<GlobalPhoneme> = read_json(&args[4])
                .as_array()
                .unwrap()
                .iter()
                .map(|p| GlobalPhoneme {
                    phoneme: p["phoneme"].as_str().unwrap().to_string(),
                    start: p["start"].as_f64().unwrap(),
                    end: p["end"].as_f64().unwrap(),
                    start_frame: 0,
                    end_frame: 0,
                    peak_frame: p["peak_frame"].as_u64().unwrap_or(0) as usize,
                    peak_timestamp: 0.0,
                    confidence: 0.0,
                    is_recovered: p["is_recovered"].as_bool().unwrap_or(false),
                })
                .collect();
            let asm = Assembly {
                logprobs: read_f32_bin(&args[5]),
                vocab: args[6].parse().unwrap(),
                total_frames: args[7].parse().unwrap(),
                phonemes,
            };
            let tokens = pipeline::align(&asm, &load_token2id(&args[8]), &pcm, &pauses, dur, pipeline::DEFAULT_BLANK_PENALTY);
            println!("phase4 ok: {} aligned", tokens.len());
            write_json(&args[9], &Value::Array(tokens));
        }
        "phase5" => {
            // phase5 <pcm.f32> <aligned.json> <lp.f32> <vocab> <data_dir> <tokens> <out.json>
            let pcm = read_f32_bin(&args[2]);
            let aligned_j = read_json(&args[3]);
            let lp = read_f32_bin(&args[4]);
            let vocab: usize = args[5].parse().unwrap();
            let reference = pipeline::Reference::load(&args[6]).expect("reference data");
            let map = load_token2id(&args[7]);
            let segs = pipeline::match_words(aligned_j.as_array().unwrap(), &pcm, &lp, vocab, &map, &reference);
            println!("phase5 ok: {} segs", segs.len());
            write_json(&args[8], &Value::Array(segs));
        }
        "phase6" => {
            // phase6 <segments.json> <data_dir> <out_dir>
            let segs_j = read_json(&args[2]);
            let segs = segs_j.as_array().unwrap().clone();
            let data_dir = &args[3];
            let out_dir = &args[4];
            let verses = load_verses(data_dir);
            let out_doc = export::output_dict(&segs);
            let min_doc = minimal_export::encode_minimal_timings(&out_doc, &verses).expect("minimal export");
            fs::create_dir_all(out_dir).expect("mkdir");
            write_json(&format!("{out_dir}/output.json"), &out_doc);
            fs::write(
                format!("{out_dir}/output_min.json"),
                serde_json::to_string(&min_doc).expect("ser min"),
            )
            .expect("write min");
            println!("phase6 ok");
        }
        "phase7" => {
            // phase7 <segments.json> <data_dir> <out.json>
            let mut segs = read_json(&args[2]).as_array().unwrap().clone();
            let data_dir = &args[3];
            let verses = load_verses(data_dir);
            dephonemizer::populate_letter_timings(&mut segs, &verses);
            write_json(&args[4], &Value::Array(segs.clone()));
            println!("phase7 ok: {} segs", segs.len());
        }
        "phonetize" => {
            // phonetize <in.json> <out.json>  (array of {"sura": i, "text": s})
            let inp = read_json(&args[2]);
            let mut out = Vec::new();
            for item in inp.as_array().unwrap() {
                let sura = item["sura"].as_i64().unwrap() as i32;
                let text = item["text"].as_str().unwrap();
                let (ph, mp) = quran_phonetizer::quran_phonetizer(text, sura);
                let map_arr: Vec<Value> = mp
                    .iter()
                    .map(|p| json!([p.start, p.end, p.deleted]))
                    .collect();
                out.push(json!({"ph": ph, "map": map_arr}));
            }
            write_json(&args[3], &Value::Array(out));
            println!("phonetize ok: {} items", inp.as_array().unwrap().len());
        }
        other => {
            eprintln!("unknown subcommand: {other}");
            std::process::exit(2);
        }
    }
}
