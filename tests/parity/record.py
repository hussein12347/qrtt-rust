"""record.py THREADS OUT_DIR AUDIO QIRAAT... : save every model input and output of a real Python run,
for wasm_replay.mjs. Needs QRTT_PY_DIR.
"""

import os, sys, struct

th, out, audio = sys.argv[1:4]
os.environ.update(ONNX_SEGMENT_WORKERS="1", OMP_NUM_THREADS=th, ONNX_NUM_THREADS=th)
sys.path.insert(0, os.environ["QRTT_PY_DIR"])
import numpy as np, config
from src import AudioPipeline
from src.audio import AudioDecoder
import src.vad as V

os.makedirs(out, exist_ok=True)


class Rec:
    def __init__(s, sess, key, f):
        s._s, s._k, s._f = sess, key, f

    def __getattr__(s, n):
        return getattr(s._s, n)

    def run(s, names, feeds, *a):
        r = s._s.run(names, feeds, *a)
        for x in (feeds[s._k], r[0]):
            x = np.ascontiguousarray(x, dtype="<f4")
            s._f.write(struct.pack("<i", x.size))
            s._f.write(x.tobytes())
        return r


p = AudioPipeline()
p.initialize(num_threads=int(th))
pcm = AudioDecoder.load_audio_file(audio)
pcm.astype("<f4").tofile(out + "/pcm.f32")
s0, z0 = V._SILERO_SESSION_INSTANCE, p.transcriber.session
for i, q in enumerate(sys.argv[4:]):
    fv, fz = (open(out + "/" + n, "wb") if i == 0 else open(os.devnull, "wb") for n in ("vad.bin", "ctc.bin"))
    V._SILERO_SESSION_INSTANCE = Rec(s0, "input", fv)
    p.transcriber.session = Rec(z0, "x", fz)
    o = out + "/" + q
    os.makedirs(o, exist_ok=True)
    p.process_pcm(
        audio_pcm=pcm,
        output_dir=o,
        export_json_files=True,
        live_profile=False,
        json_progress=True,
        qiraat=q,
        enable_letter_timing=None,
    )
    fv.close()
    fz.close()
