"""pipeline.py [--record] THREADS OUT_DIR AUDIO QIRAAT... : the whole Python pipeline, called the way its
run.py does. Writes OUT_DIR/<qiraat>/. Needs QRTT_PY_DIR.

--record also saves the samples and every model input and output, for wasm_replay.mjs.
"""

import os, struct, sys

record = "--record" in sys.argv
threads, out, audio, *qiraat = [a for a in sys.argv[1:] if a != "--record"]
os.environ.update(
    ONNX_SEGMENT_WORKERS="1",
    OMP_NUM_THREADS=threads,
    ONNX_NUM_THREADS=threads,
    OMP_WAIT_POLICY="PASSIVE",
    KMP_BLOCKTIME="0",
)
sys.path.insert(0, os.environ["QRTT_PY_DIR"])
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import config
import src.vad
from src import AudioPipeline
from src.audio import AudioDecoder


class Recorded:
    """An ONNX session that writes down what goes in and out."""

    def __init__(self, session, name, path):
        self.session, self.name, self.file = session, name, open(path, "wb")

    def __getattr__(self, name):
        return getattr(self.session, name)

    def run(self, names, feeds, *rest):
        result = self.session.run(names, feeds, *rest)
        for x in (feeds[self.name], result[0]):
            self.file.write(struct.pack("<i", x.size) + np.ascontiguousarray(x, "<f4").tobytes())
        return result


pipeline = AudioPipeline()
pipeline.initialize(num_threads=int(threads))
pcm = AudioDecoder.load_audio_file(audio)
os.makedirs(out, exist_ok=True)
sessions = src.vad._SILERO_SESSION_INSTANCE, pipeline.transcriber.session
if record:
    pcm.astype("<f4").tofile(f"{out}/pcm.f32")
    src.vad._SILERO_SESSION_INSTANCE = Recorded(sessions[0], "input", f"{out}/vad.bin")
    pipeline.transcriber.session = Recorded(sessions[1], "x", f"{out}/ctc.bin")
for name in qiraat:
    os.makedirs(f"{out}/{name}", exist_ok=True)
    pipeline.process_pcm(
        audio_pcm=pcm,
        output_dir=f"{out}/{name}",
        export_json_files=config.EXPORT_ALL_ARTIFACTS,
        live_profile=False,
        json_progress=True,
        qiraat=name,
        enable_letter_timing=None,
    )
    if record:  # the models hear the same for every qiraa
        src.vad._SILERO_SESSION_INSTANCE, pipeline.transcriber.session = sessions
