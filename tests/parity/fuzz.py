"""fuzz.py REF_ROOT PHASE_TEST_BIN SEED0 COUNT : splice and corrupt saved recordings at random (wrong,
missing, repeated and skipped sounds, noise, level changes) and compare phases 2, 4, 5, 6 and 7.

REF_ROOT holds the folders written by run.py. Needs QRTT_PY_DIR, QRTT_DATA, ORT_DYLIB_PATH.
LIMIT is the time budget in seconds (default 50). Inputs that differ are kept in REF_ROOT/fuzz.
"""

import os, sys, json, dataclasses, subprocess, time, random, shutil, traceback

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.environ["QRTT_PY_DIR"])
import numpy as np, config
from src.vad import QuranSilenceVAD
from src.aligner.ctc_aligner import CtcViterbiAligner
from src.matching.matcher import QuranMatcher
from src.dephonemizer import populate_letter_timings
from src.models import PipelineResult, PhonemeToken

S, binp, seed0, count = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
out = S + "/fuzz"
t2i = {}
for l in open(os.environ["QRTT_DATA"] + "/onnx/tokens.txt", encoding="utf-8"):
    p = l.split()
    if len(p) == 2:
        t2i[p[0]] = int(p[1])
names = [t for t in t2i if not t.startswith("<")]
REFS = sorted(r for r in os.listdir(S) if os.path.exists(f"{S}/{r}/meta.json"))
C = {}


def load(r):
    if r not in C:
        d = f"{S}/{r}"
        m = json.load(open(d + "/meta.json"))
        C[r] = (
            np.memmap(d + "/pcm.f32", "<f4", "r"),
            np.memmap(d + "/lp.f32", "<f4", "r").reshape(-1, m["vocab"]),
            json.load(open(d + "/rec.json", encoding="utf-8")),
        )
    return C[r]


FL = {f.name for f in dataclasses.fields(PhonemeToken)}


def enc(o):
    return o.item() if isinstance(o, np.generic) else o.tolist()


def case(seed, d):
    R = random.Random(seed)
    G = np.random.default_rng(seed)
    P = []
    L = []
    T = []
    off = 0
    for _ in range(R.choice([1, 1, 2, 3])):
        pcm, lp, rec = load(R.choice(REFS))
        n = len(lp)
        w = min(n, int(R.uniform(15, 70) * 25))
        a = R.randint(0, n - w)
        P.append(np.array(pcm[a * 640 : (a + w) * 640]))
        L.append(np.array(lp[a : a + w]))
        if len(P[-1]) < w * 640:
            P[-1] = np.pad(P[-1], (0, w * 640 - len(P[-1])))
        for x in rec:
            if x["start"] >= a * 0.04 and x["end"] <= (a + w) * 0.04 - 0.3 and (x.get("peak_frame") or a) >= a:
                y = dict(x)
                s = (off - a) * 0.04
                for k in ("start", "end", "peak_timestamp", "raw_start", "raw_end"):
                    if y.get(k) is not None:
                        y[k] = round(y[k] + s, 3)
                for k in ("start_frame", "end_frame", "peak_frame"):
                    if y.get(k) is not None and y[k] >= 0:
                        y[k] += off - a
                T.append(y)
        off += w
    pcm = np.concatenate(P).astype(np.float32)
    lp = np.concatenate(L).astype(np.float32)
    mode = R.choice(["clean", "subst", "drop", "repeat", "skip", "mix", "mix"])
    if mode in ("subst", "mix"):
        for y in T:
            if R.random() < 0.04:
                y["phoneme"] = R.choice(names)
    if mode in ("repeat", "mix") and len(T) > 60:
        for _ in range(R.randint(1, 3)):
            k = R.randint(8, 40)
            i = R.randint(0, len(T) - 2 * k - 1) if len(T) > 2 * k + 1 else 0
            for j in range(min(k, len(T) - i - k)):
                T[i + k + j]["phoneme"] = T[i + j]["phoneme"]
    if mode in ("drop", "mix"):
        T = [y for y in T if R.random() > 0.05]
    if mode in ("skip", "mix") and len(T) > 60:
        k = R.randint(5, 40)
        i = R.randint(0, len(T) - k - 1)
        del T[i : i + k]
    if R.random() < 0.4:
        lp = (lp + G.normal(0, R.choice([0.2, 1.0]), lp.shape)).astype(np.float32)
    if R.random() < 0.4:
        pcm = (pcm * R.choice([0.05, 0.3, 1.0]) + G.normal(0, R.choice([1e-4, 3e-3]), len(pcm))).astype(np.float32)
    if len(T) < 3:
        return mode, "skipped"
    os.makedirs(d, exist_ok=True)
    W = lambda n, o: json.dump(o, open(f"{d}/{n}", "w", encoding="utf-8"), ensure_ascii=False, default=enc)
    A = lambda xs: [dataclasses.asdict(x) for x in xs]
    dur = len(pcm) / 16000
    toks = [PhonemeToken(**{k: v for k, v in y.items() if k in FL}) for y in T]
    pcm.tofile(d + "/pcm.f32")
    lp.tofile(d + "/lp.f32")
    W("rec.json", A(toks))
    W("meta.json", dict(vocab=lp.shape[1], total_frames=len(lp), dur=dur))
    v = QuranSilenceVAD()
    s, pi, pt = v.detect_speech_and_pauses(pcm)
    W(
        "vad.json",
        {
            "noise_floor_db": v.noise_floor_db,
            "silence_threshold_db": v.silence_threshold_db,
            "segments": A(s),
            "pauses": A(pi),
            "cut_points": pt,
        },
    )
    al = CtcViterbiAligner.align_phonemes(
        target_phonemes=toks,
        audio_duration=dur,
        token2id=t2i,
        logprobs_matrix=lp,
        num_frames=len(lp),
        custom_blank_id=config.BLANK_ID,
        audio_pcm=pcm,
        pause_intervals=pi,
    )
    W("aligned.json", A(al))
    seg = M.match_segments(aligned_phonemes=al, audio_duration=dur, audio_pcm=pcm, logprobs_matrix=lp, token2id=t2i)
    W("segs.json", A(seg))
    for x in seg:
        x.sub_segments = x.sub_segments or None
        for i, u in enumerate(x.sub_segments or []):
            u.sub_segment_number = i + 1
    W("segs7in.json", A(seg))
    populate_letter_timings(seg)
    W("segs7.json", A(seg))
    PipelineResult(
        audio_duration_seconds=dur,
        raw_phonemes=[],
        recovered_phonemes=[],
        recovery_events=[],
        recovery_summary=None,
        ctc_aligned_phonemes=al,
        segments=seg,
        pause_timestamps=pt,
        pause_intervals=pi,
    ).export_json(d + "/export")
    return (
        mode,
        f"{len(set(x['surah_number'] for x in A(seg)))} surahs {len(seg)} ayahs {sum(bool(x.sub_segments) for x in seg)} repeated",
    )


M = QuranMatcher()
t0 = time.time()
ok = bad = err = 0
LIM = float(os.environ.get("LIMIT", "50"))
for seed in range(seed0, seed0 + count):
    if time.time() - t0 > LIM:
        break
    d = f"{out}/{seed}"
    try:
        info = case(seed, d)
    except Exception as e:
        err += 1
        print(seed, "PYTHON ERROR", repr(e)[:200], traceback.extract_tb(e.__traceback__)[-1][:3])
        shutil.rmtree(d, ignore_errors=True)
        continue
    if info[1] == "skipped":
        continue
    r = subprocess.run(
        [sys.executable, HERE + "/compare.py", d, binp, "24567"], capture_output=True, text=True, encoding="utf-8"
    )
    if "DIFF" in r.stdout or r.returncode:
        bad += 1
        print(
            seed,
            *info,
            "\n" + "\n".join(l for l in r.stdout.splitlines() if "EXACT" not in l)[:1200],
            r.stderr[-300:],
            flush=True,
        )
    else:
        ok += 1
        shutil.rmtree(d, ignore_errors=True)
print(f"seeds from {seed0}: {ok} exact, {bad} differ, {err} python errors, {time.time() - t0:.0f}s")
sys.exit(bool(bad))
