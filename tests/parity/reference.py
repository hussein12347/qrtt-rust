"""reference.py AUDIO OUT_DIR : run the Python pipeline phase by phase and save what goes in and out.

Needs QRTT_PY_DIR, the QuranReciteToText folder. One ONNX thread, like phase_test.
"""

import copy, dataclasses, json, os, sys

os.environ.update(
    dict.fromkeys(("ONNX_NUM_THREADS", "ONNX_SEGMENT_WORKERS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1")
)
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["QRTT_PY_DIR"])
import numpy as np
import config
from src import AudioPipeline
from src.aligner.ctc_aligner import CtcViterbiAligner
from src.audio import AudioDecoder
from src.dephonemizer import populate_letter_timings
from src.models import PipelineResult
from src.transcriber import SpeechRecoveryEngine
from src.vad import QuranSilenceVAD

plain = lambda o: o.item() if isinstance(o, np.generic) else o.tolist()


def save(path, o):
    rows = [dataclasses.asdict(x) for x in o] if isinstance(o, list) else o
    json.dump(rows, open(path, "w", encoding="utf-8"), ensure_ascii=False, default=plain)


def save_vad(out, pcm):
    segments, pauses, cuts = QuranSilenceVAD().detect_speech_and_pauses(pcm)
    rows = lambda xs: [dataclasses.asdict(x) for x in xs]
    save(f"{out}/vad.json", {"segments": rows(segments), "pauses": rows(pauses)})
    return pauses, cuts


def save_from_alignment(out, pcm, logprobs, phonemes, pauses, cuts, token2id, matcher, raw=(), recovery=None):
    """Phases 4 to 7 on the phonemes heard. Returns the ayahs."""
    pcm.astype("<f4").tofile(f"{out}/pcm.f32")
    logprobs.astype("<f4").tofile(f"{out}/lp.f32")
    save(f"{out}/rec.json", phonemes)
    duration = len(pcm) / 16000
    common = dict(audio_duration=duration, token2id=token2id, logprobs_matrix=logprobs, audio_pcm=pcm)
    aligned = CtcViterbiAligner.align_phonemes(
        target_phonemes=phonemes,
        num_frames=len(logprobs),
        custom_blank_id=config.BLANK_ID,
        pause_intervals=pauses,
        **common,
    )
    save(f"{out}/aligned.json", aligned)
    ayahs = matcher.match_segments(aligned_phonemes=aligned, **common)
    save(f"{out}/segs.json", ayahs)
    for ayah in ayahs:
        ayah.sub_segments = ayah.sub_segments or None
        for i, part in enumerate(ayah.sub_segments or []):
            part.sub_segment_number = i + 1
    save(f"{out}/segs7in.json", ayahs)
    populate_letter_timings(ayahs)
    save(f"{out}/segs7.json", ayahs)
    PipelineResult(
        audio_duration_seconds=duration,
        raw_phonemes=list(raw),
        recovered_phonemes=phonemes if recovery else [],
        recovery_events=recovery.recovery_events if recovery else [],
        recovery_summary=recovery.recovery_summary if recovery else None,
        ctc_aligned_phonemes=aligned,
        segments=ayahs,
        pause_timestamps=cuts,
        pause_intervals=pauses,
    ).export_json(f"{out}/export")
    save(f"{out}/meta.json", {"vocab": logprobs.shape[1]})
    return ayahs


def main(audio, out):
    os.makedirs(out, exist_ok=True)
    pipeline = AudioPipeline()
    pipeline.initialize(num_threads=1)
    pcm = AudioDecoder.load_audio_file(audio)
    save_vad(out, pcm)
    pipeline.transcriber._extract_fbank(pcm).astype("<f4").tofile(f"{out}/fb.f32")
    heard = pipeline.transcriber.transcribe_audio(audio=pcm)
    raw = copy.deepcopy(heard.phonemes)
    save(f"{out}/raw.json", raw)
    recovery = SpeechRecoveryEngine.recover_speech(
        audio_pcm=pcm,
        initial_phonemes=heard.phonemes,
        audio_duration=len(pcm) / 16000,
        transcriber=pipeline.transcriber,
        logprobs_matrix=heard.logprobs_matrix,
        noise_floor_db=heard.noise_floor_db,
    )
    save_from_alignment(
        out,
        pcm,
        heard.logprobs_matrix,
        recovery.recovered_phonemes,
        heard.pause_intervals,
        heard.pause_timestamps,
        pipeline.transcriber.token2id,
        pipeline.matcher,
        raw,
        recovery,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
