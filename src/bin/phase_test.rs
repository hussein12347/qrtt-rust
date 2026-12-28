//! Standalone phase-by-phase verification harness.
//! Tests each of the 7 pipeline phases in isolation against Python's exact inputs/outputs.

use std::collections::HashMap;
use std::fs;
use serde_json::{json, Value};

use qrtt_vad::aligner::ctc_aligner;
use qrtt_vad::audio;
use qrtt_vad::config;
use qrtt_vad::dephonemizer;
use qrtt_vad::matching;
use qrtt_vad::minimal_export;
use qrtt_vad::models;
use qrtt_vad::np;
use qrtt_vad::pipeline;
use qrtt_vad::quran_phonetizer;
use qrtt_vad::transcriber;
use qrtt_vad::vad;

fn read_f32_bin(path: &str) -> Vec<f32> {
    let raw = fs::read(path).expect("read f32 bin");
    raw.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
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
    let mut m = HashMap::new();
    let txt = fs::read_to_string(path).expect("tokens.txt");
    for line in txt.lines() {
        let line = line.trim_end_matches(&['\r', '\n'][..]);
        if line.is_empty() {
            continue;
        }
        if let Some((tok, idx)) = line.rsplit_once(' ') {
            if let Ok(i) = idx.trim().parse::<i32>() {
                m.insert(tok.to_string(), i);
            }
        }
    }
    m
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
            let pcm = audio::load_audio_file(&args[2], true).expect("phase1 decode");
            write_f32_bin(&args[3], &pcm);
            println!("phase1 ok: {} samples", pcm.len());
        }
        "phase2" => {
            // phase2 <pcm.f32> <silero.onnx> <out.json>
            let pcm = read_f32_bin(&args[2]);
            let env = pipeline::ort_env().expect("ort env");
            let mut sess = vad::Silero::new(&args[3], 1, env).expect("silero");
            let res = vad::detect(&pcm, &vad::Params::default(), &mut sess).expect("vad");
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
            let total_fb = fb.len() / transcriber::NUM_BINS;
            let env = pipeline::ort_env().expect("ort env");
            let mut c = transcriber::Ctc::new(&args[4], &args[5], 1, env).expect("ctc");
            let mut all_results = Vec::new();
            for seg in &segments {
                let s_fb = (seg.padded_start * 100.0).round_ties_even().max(0.0) as usize;
                let e_fb = ((seg.padded_end * 100.0).round_ties_even().max(0.0) as usize).min(total_fb);
                let feats = if e_fb > s_fb {
                    fb[s_fb * transcriber::NUM_BINS..e_fb * transcriber::NUM_BINS].to_vec()
                } else {
                    vec![]
                };
                all_results.push(c.transcribe(&feats, true).expect("transcribe seg"));
            }
            let mut asm = config::assemble(dur, &segments, &all_results);
            let pre_rec: Vec<Value> = asm
                .phonemes
                .iter()
                .map(|p| {
                    json!({
                        "phoneme": p.phoneme, "start": p.start, "end": p.end,
                        "confidence": p.confidence, "start_frame": p.start_frame,
                        "end_frame": p.end_frame, "peak_frame": p.peak_frame,
                        "peak_timestamp": p.peak_timestamp, "is_recovered": p.is_recovered,
                    })
                })
                .collect();
            let rec = transcriber::recover(&pcm, dur, &mut asm.phonemes, &mut asm.logprobs, asm.vocab, &mut c);
            let post_rec: Vec<Value> = asm
                .phonemes
                .iter()
                .map(|p| {
                    json!({
                        "phoneme": p.phoneme, "start": p.start, "end": p.end,
                        "confidence": p.confidence, "start_frame": p.start_frame,
                        "end_frame": p.end_frame, "peak_frame": p.peak_frame,
                        "peak_timestamp": p.peak_timestamp, "is_recovered": p.is_recovered,
                    })
                })
                .collect();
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
                    "speech_holes_detected": rec.holes,
                }),
            );
            println!("phase3 ok: {} raw, {} post-rec", pre_rec.len(), post_rec.len());
        }
        "phase4" => {
            // phase4 <pcm.f32> <pauses.json> <phonemes.json> <lp.f32> <vocab> <total_frames> <tokens> <out.json>
            let pcm = read_f32_bin(&args[2]);
            let dur = pcm.len() as f64 / vad::SR as f64;
            let pauses_j = read_json(&args[3]);
            let pauses: Vec<(f64, f64)> = pauses_j
                .as_array()
                .unwrap()
                .iter()
                .map(|p| (p["start"].as_f64().unwrap(), p["end"].as_f64().unwrap()))
                .collect();
            let ph_j = read_json(&args[4]);
            let phs = ph_j.as_array().unwrap();
            let lp = read_f32_bin(&args[5]);
            let vocab: usize = args[6].parse().unwrap();
            let total_frames: usize = args[7].parse().unwrap();
            let map = load_token2id(&args[8]);
            let b_id: i32 = config::BLANK_ID as i32;
            let names: Vec<String> = phs.iter().map(|p| p["phoneme"].as_str().unwrap().to_string()).collect();
            let token_ids: Vec<i32> = names.iter().map(|n| *map.get(n).unwrap_or(&b_id)).collect();
            let peaks: Vec<i32> = phs.iter().map(|p| p["peak_frame"].as_i64().unwrap_or(-1) as i32).collect();
            let core = ctc_aligner::align_core(&lp, vocab, total_frames, &token_ids, b_id, 4.0, &peaks);
            let mut pl = ctc_aligner::run_pipeline(
                &core.raw_starts,
                &core.raw_ends,
                &core.peak_frames,
                &core.peak_conf,
                &names,
                &pcm,
                &pauses,
                total_frames,
                &lp,
                vocab,
                &token_ids,
                &map,
                b_id,
                6.375,
                0.04,
                dur,
            );
            for (k, t) in pl.tokens.iter_mut().enumerate() {
                t["raw_start"] = json!(np::round_dec(phs[k]["start"].as_f64().unwrap(), 3));
                t["raw_end"] = json!(np::round_dec(phs[k]["end"].as_f64().unwrap(), 3));
                t["is_recovered"] = json!(phs[k]["is_recovered"].as_bool().unwrap_or(false));
            }
            write_json(&args[9], &Value::Array(pl.tokens.clone()));
            println!("phase4 ok: {} aligned", pl.tokens.len());
        }
        "phase5" => {
            // phase5 <pcm.f32> <aligned.json> <lp.f32> <vocab> <data_dir> <tokens> <out.json>
            let pcm = read_f32_bin(&args[2]);
            let aligned_j = read_json(&args[3]);
            let lp = read_f32_bin(&args[4]);
            let vocab: usize = args[5].parse().unwrap();
            let data_dir = &args[6];
            let map = load_token2id(&args[7]);
            let mut held_starts = matching::matcher::HeldMap::new();
            let mut held_ends = matching::matcher::HeldMap::new();
            let mut mtoks = Vec::new();
            for t in aligned_j.as_array().unwrap() {
                let pf = t["peak_frame"].as_i64();
                let ph = t["phoneme"].as_str().unwrap().to_string();
                if let Some(b) = t["baseline_start"].as_f64() {
                    held_starts.insert((pf, ph.clone()), b);
                }
                if let Some(b) = t["baseline_end"].as_f64() {
                    held_ends.insert((pf, ph.clone()), b);
                }
                mtoks.push(matching::matcher::Tok {
                    phoneme: ph,
                    start: t["start"].as_f64().unwrap(),
                    end: t["end"].as_f64().unwrap(),
                    confidence: t["confidence"].as_f64().unwrap(),
                    peak_frame: pf,
                    peak_timestamp: t["peak_timestamp"].as_f64(),
                    raw_start: t["raw_start"].as_f64(),
                    raw_end: t["raw_end"].as_f64(),
                    is_recovered: t["is_recovered"].as_bool().unwrap_or(false),
                });
            }
            let verses = matching::reference::load_verses(&format!("{data_dir}/ordered_quran_phonemes.json"));
            let mut ps = matching::detector::PhoneticSearch::new();
            ps.load(&format!("{data_dir}/ref_norm_ph.txt"), &format!("{data_dir}/ph_index.npy"))
                .expect("phonetic index");
            let det = matching::detector::SurahDetector::new(ps);
            let ref1 = matching::reference::SurahReferenceData::new(1, &verses);
            let mcfg = matching::matcher::MatchConfig::default();
            let (segs, _sections) = matching::pipeline::match_segments_full(
                &mtoks,
                &pcm,
                &held_starts,
                &held_ends,
                &verses,
                &det,
                &ref1,
                &mcfg,
                None,
                None,
                &lp,
                vocab,
                &map,
                config::BLANK_ID as i32,
                6.375,
            );
            write_json(&args[8], &Value::Array(segs.clone()));
            println!("phase5 ok: {} segs", segs.len());
        }
        "phase6" => {
            // phase6 <segments.json> <data_dir> <out_dir>
            let segs_j = read_json(&args[2]);
            let segs = segs_j.as_array().unwrap().clone();
            let data_dir = &args[3];
            let out_dir = &args[4];
            let verses = matching::reference::load_verses(&format!("{data_dir}/ordered_quran_phonemes.json"));
            let out_doc = models::output_dict(&segs);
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
            let verses = matching::reference::load_verses(&format!("{data_dir}/ordered_quran_phonemes.json"));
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
