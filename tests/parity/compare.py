"""compare.py REF_DIR PHASE_TEST_BIN [phases] : give Rust the inputs saved by reference.py, one phase
at a time, and compare every output value. Exits 1 on any difference.

Needs QRTT_DATA and ORT_DYLIB_PATH; phase 1 also needs AUDIO. "SHOW=20" prints more differences.
"""

import os, sys, json, subprocess, numpy as np
from values import leaves

sys.stdout.reconfigure(encoding="utf-8")
failed = []
ref, binp = sys.argv[1], sys.argv[2]
ph = sys.argv[3] if len(sys.argv) > 3 else "1234567"
D = os.environ["QRTT_DATA"]
audio = os.environ.get("AUDIO")
MODEL = os.environ.get("QRTT_MODEL", f"{D}/onnx/zipformer_p_arabic_v3.int8.onnx")
o = f"{ref}/rs"
os.makedirs(o, exist_ok=True)
J = lambda f: json.load(open(f, encoding="utf-8"))
F = lambda f: np.fromfile(f, "<f4")


def W(n, x):
    json.dump(x, open(f"{o}/{n}", "w", encoding="utf-8"), ensure_ascii=False)
    return f"{o}/{n}"


def run(*a):
    r = subprocess.run([binp, *map(str, a)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        print("  RUST FAILED", a[0], r.stderr[-600:])
        raise SystemExit(1)


def rep(n, d, extra=""):
    failed.extend(d[:1])
    print(f"{os.path.basename(ref):11s} {n:22s} {'EXACT' if not d else 'DIFF ' + str(len(d))} {extra}")
    for x in d[: int(os.environ.get("SHOW", "4"))]:
        print("     ", str(x)[:230])


def arr(n, a, b):
    if len(a) != len(b):
        return rep(n, [("len", len(a), len(b))])
    k = int((a != b).sum())
    rep(n, [("values", k, len(a))] if k else [], f"max abs err {float(np.abs(a - b).max()) if len(a) else 0:.3g}")


m = J(f"{ref}/meta.json")
pcm = f"{ref}/pcm.f32"
if "1" in ph and audio:
    run("phase1", audio, f"{o}/pcm.f32")
    arr("P1 audio", F(pcm), F(f"{o}/pcm.f32"))
    os.remove(f"{o}/pcm.f32")
if "2" in ph:
    run("phase2", pcm, f"{D}/onnx/silero_vad_half.onnx", f"{o}/vad.json")
    a, b = J(f"{ref}/vad.json"), J(f"{o}/vad.json")
    a["segments"] = [
        {
            **{k: s[k] for k in ("segment_id", "start_sample", "end_sample")},
            **{k: s[k + "_sec"] for k in ("raw_start", "raw_end", "padded_start", "padded_end")},
        }
        for s in a["segments"]
    ]
    a["pauses"] = [
        dict(
            start=p["start_sec"],
            end=p["end_sec"],
            duration=p["duration_sec"],
            type=p["pause_type"],
            cut_point=p["cut_point"],
            min_energy_db=None if p["min_energy_db"] is None else round(p["min_energy_db"], 1),
        )
        for p in a["pauses"]
    ]
    rep("P2 vad", leaves(a, b), f"{len(a['segments'])} segs {len(a['pauses'])} pauses")
if "3" in ph:
    s = W(
        "segs_in.json",
        [
            {
                **{k: s[k] for k in ("segment_id", "start_sample", "end_sample")},
                **{k: s[k + "_sec"] for k in ("raw_start", "raw_end", "padded_start", "padded_end")},
            }
            for s in J(f"{ref}/vad.json")["segments"]
        ],
    )
    run("fbank", pcm, f"{o}/fb.f32")
    arr("P3a fbank", F(f"{ref}/fb.f32"), F(f"{o}/fb.f32"))
    os.remove(f"{o}/fb.f32")
    run("phase3", pcm, s, MODEL, f"{D}/onnx/tokens.txt", f"{o}/p3.json", f"{o}/lp.f32")
    b = J(f"{o}/p3.json")
    drop = lambda L: [{k: v for k, v in x.items() if v is not None} for x in L]
    a = J(f"{ref}/raw.json")
    rep("P3b phonemes", leaves(drop(a), b["raw_phonemes"]), f"{len(a)} tokens")
    a = J(f"{ref}/rec.json")
    rep("P3c recovery", leaves(drop(a), b["recovered_phonemes"]), f"{sum(x['is_recovered'] for x in a)} recovered")
    arr("P3d logprobs", F(f"{ref}/lp.f32"), F(f"{o}/lp.f32"))
    os.remove(f"{o}/lp.f32")
if "4" in ph:
    pz = W("pauses.json", [dict(start=p["start_sec"], end=p["end_sec"]) for p in J(f"{ref}/vad.json")["pauses"]])
    run(
        "phase4",
        pcm,
        pz,
        f"{ref}/rec.json",
        f"{ref}/lp.f32",
        m["vocab"],
        m["total_frames"],
        f"{D}/onnx/tokens.txt",
        f"{o}/aligned.json",
    )
    a, b = J(f"{ref}/aligned.json"), J(f"{o}/aligned.json")
    rep("P4 ctc align", leaves(a, b), f"{len(a)} tokens")
if "5" in ph:
    run("phase5", pcm, f"{ref}/aligned.json", f"{ref}/lp.f32", m["vocab"], D, f"{D}/onnx/tokens.txt", f"{o}/segs.json")
    a, b = J(f"{ref}/segs.json"), J(f"{o}/segs.json")
    rep("P5 matching", leaves(a, b), f"{len(a)} ayahs {sum(len(s['words']) for s in a)} words")
if "6" in ph:
    run("phase6", f"{ref}/segs7.json", D, f"{o}/exp")
    for n in ("output.json", "output_min.json"):
        x, y = open(f"{ref}/export/{n}", encoding="utf-8").read(), open(f"{o}/exp/{n}", encoding="utf-8").read()
        rep("P6 " + n, leaves(json.loads(x), json.loads(y)), "")
if "7" in ph:
    run("phase7", f"{ref}/segs7in.json", D, f"{o}/segs7.json")
    a, b = J(f"{ref}/segs7.json"), J(f"{o}/segs7.json")
    rep("P7 letters", leaves(a, b), f"{sum(len(w['letters'] or []) for s in a for w in s['words'])} letters")
sys.exit(bool(failed))
