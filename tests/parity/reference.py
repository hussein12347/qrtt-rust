"""reference.py AUDIO OUT_DIR : run the Python pipeline phase by phase and save what goes in and out.

Needs QRTT_PY_DIR, the QuranReciteToText folder. One ONNX thread, like phase_test.
"""

import os, sys, json, dataclasses, time, copy

os.environ.update(
    ONNX_NUM_THREADS="1",
    ONNX_SEGMENT_WORKERS="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    PYTHONDONTWRITEBYTECODE="1",
)
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["QRTT_PY_DIR"])
import numpy as np

audio, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
import config
from src import AudioPipeline
from src.audio import AudioDecoder
from src.vad import QuranSilenceVAD
from src.transcriber import SpeechRecoveryEngine
from src.aligner.ctc_aligner import CtcViterbiAligner
from src.dephonemizer import populate_letter_timings
from src.models import PipelineResult


def enc(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def W(n, o):
    json.dump(o, open(f"{out}/{n}", "w", encoding="utf-8"), ensure_ascii=False, default=enc)


A = lambda xs: [dataclasses.asdict(x) for x in xs]
T = {}
t = time.time()


def lap(n):
    global t
    T[n] = round(time.time() - t, 2)
    t = time.time()


p = AudioPipeline()
p.initialize(num_threads=1)
lap("init")
pcm = AudioDecoder.load_audio_file(audio)
pcm.astype("<f4").tofile(f"{out}/pcm.f32")
lap("p1")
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
lap("p2")
p.transcriber._extract_fbank(pcm).astype("<f4").tofile(f"{out}/fb.f32")
raw = p.transcriber.transcribe_audio(audio=pcm)
dur = len(pcm) / 16000
W("raw.json", A(raw.phonemes))
raw_ph = copy.deepcopy(raw.phonemes)
r = SpeechRecoveryEngine.recover_speech(
    audio_pcm=pcm,
    initial_phonemes=raw.phonemes,
    audio_duration=dur,
    transcriber=p.transcriber,
    logprobs_matrix=raw.logprobs_matrix,
    noise_floor_db=raw.noise_floor_db,
)
W("rec.json", A(r.recovered_phonemes))
W("rec_sum.json", r.recovery_summary.to_dict())
raw.logprobs_matrix.astype("<f4").tofile(f"{out}/lp.f32")
lap("p3")
al = CtcViterbiAligner.align_phonemes(
    target_phonemes=r.recovered_phonemes,
    audio_duration=dur,
    token2id=p.transcriber.token2id,
    logprobs_matrix=raw.logprobs_matrix,
    num_frames=raw.num_frames,
    custom_blank_id=config.BLANK_ID,
    audio_pcm=pcm,
    pause_intervals=raw.pause_intervals,
)
W("aligned.json", A(al))
lap("p4")
seg = p.matcher.match_segments(
    aligned_phonemes=al,
    audio_duration=dur,
    audio_pcm=pcm,
    logprobs_matrix=raw.logprobs_matrix,
    token2id=p.transcriber.token2id,
)
W("segs.json", A(seg))
lap("p5")
for x in seg:
    if not x.sub_segments:
        x.sub_segments = None
    else:
        for i, u in enumerate(x.sub_segments):
            u.sub_segment_number = i + 1
W("segs7in.json", A(seg))
populate_letter_timings(seg)
W("segs7.json", A(seg))
lap("p7")
PipelineResult(
    audio_duration_seconds=dur,
    raw_phonemes=raw_ph,
    recovered_phonemes=r.recovered_phonemes,
    recovery_events=r.recovery_events,
    recovery_summary=r.recovery_summary,
    ctc_aligned_phonemes=al,
    segments=seg,
    pause_timestamps=raw.pause_timestamps,
    pause_intervals=raw.pause_intervals,
).export_json(f"{out}/export")
lap("p6")
W("meta.json", {"vocab": int(raw.vocab_size), "total_frames": int(raw.num_frames), "dur": dur, "timing": T})
print(os.path.basename(out), dur, T)
