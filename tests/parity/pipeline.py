"""pipeline.py THREADS OUT_DIR AUDIO QIRAAT... : the whole Python pipeline, called the way its run.py does.
Writes OUT_DIR/<qiraat>/. Needs QRTT_PY_DIR.
"""

import os, sys

th, out, audio = sys.argv[1:4]
os.environ.update(
    ONNX_SEGMENT_WORKERS="1", OMP_NUM_THREADS=th, ONNX_NUM_THREADS=th, OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0"
)
sys.path.insert(0, os.environ["QRTT_PY_DIR"])
sys.stdout.reconfigure(encoding="utf-8")
import config
from src import AudioPipeline
from src.audio import AudioDecoder

p = AudioPipeline()
p.initialize(num_threads=int(th))
pcm = AudioDecoder.load_audio_file(audio)
for q in sys.argv[4:]:
    o = f"{out}/{q}"
    os.makedirs(o, exist_ok=True)
    p.process_pcm(
        audio_pcm=pcm,
        output_dir=o,
        export_json_files=config.EXPORT_ALL_ARTIFACTS,
        live_profile=False,
        json_progress=True,
        qiraat=q,
        enable_letter_timing=None,
    )
