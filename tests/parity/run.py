"""Compare the Rust engine with the Python pipeline it was ported from.

    python tests/parity/run.py QURAN_RECITE_TO_TEXT_DIR WORK_DIR AUDIO... [--qiraat hafs,warsh]
                               [--phases 1234567] [--threads 2] [--jobs 2]

For each recording: every phase alone, fed with Python's own inputs, then the whole pipeline from
the audio file to the exported JSON. Everything is compared exactly. Python's phase results are kept
in WORK_DIR and reused, so a second run only takes the Rust time; delete WORK_DIR after changing
the Python code. Build first: cargo build --release
"""

import argparse
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import onnxruntime

from values import leaves

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXE = ".exe" if os.name == "nt" else ""


def onnxruntime_library():
    """The library the Python side runs on, so that both use the same version."""
    folder = os.path.join(os.path.dirname(onnxruntime.__file__), "capi")
    for pattern in ("onnxruntime.dll", "libonnxruntime.so*", "libonnxruntime*.dylib"):
        for path in glob.glob(os.path.join(folder, pattern)):
            return path
    sys.exit(f"no ONNX Runtime library in {folder}")


def run(env, *cmd):
    r = subprocess.run(
        [str(c) for c in cmd], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return r.returncode, r.stdout, r.stderr


def compare_exports(name, py, rs):
    ok, lines = True, []
    names = lambda d: {f for f in os.listdir(d) if f.endswith(".json")}
    if names(py) != names(rs):
        ok = False
        lines.append(f"{name} files differ: {sorted(names(py) ^ names(rs))}")
    for f in sorted(names(py) & names(rs)):
        a, b = (json.load(open(os.path.join(d, f), encoding="utf-8")) for d in (py, rs))
        diff = leaves(a, b)
        ok &= not diff
        lines.append(f"{name} {f:28s} {'EXACT' if not diff else f'DIFF {len(diff)} {diff[:3]}'}")
    return ok, lines


def recording(audio, a, env):
    name = os.path.splitext(os.path.basename(audio))[0]
    ref = os.path.join(a.work, name)
    env = {**env, "AUDIO": audio}
    ok, lines = True, []
    if a.phases:
        if not os.path.exists(os.path.join(ref, "meta.json")):
            code, _, err = run(env, sys.executable, os.path.join(HERE, "reference.py"), audio, ref)
            if code:
                return False, [f"{name}: Python failed: {err[-600:]}"]
        code, out, err = run(
            env, sys.executable, os.path.join(HERE, "compare.py"), ref, a.bin + "/phase_test" + EXE, a.phases
        )
        ok &= code == 0
        lines += out.splitlines() + ([err[-600:]] if code and err else [])
    full = os.path.join(ref, "pipeline")
    code, _, err = run(
        env, sys.executable, os.path.join(HERE, "pipeline.py"), a.threads, full + "/python", audio, *a.qiraat
    )
    if code:
        return False, lines + [f"{name}: Python pipeline failed: {err[-600:]}"]
    for q in a.qiraat:
        out_dir = f"{full}/rust/{q}"
        os.makedirs(out_dir, exist_ok=True)
        for old in glob.glob(glob.escape(out_dir) + "/*.json"):
            os.remove(old)
        code, _, err = run(
            env,
            a.bin + "/qrtt_vad" + EXE,
            "--audio",
            audio,
            "--export-dir",
            out_dir,
            "--data-dir",
            env["QRTT_DATA"],
            "--qiraat",
            q,
            "--threads",
            a.threads,
        )
        if code:
            ok = False
            lines.append(f"{name} {q}: Rust failed: {err[-600:]}")
            continue
        same, more = compare_exports(f"{name} pipeline {q}", f"{full}/python/{q}", out_dir)
        ok &= same
        lines += more
    return ok, lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("python_dir")
    p.add_argument("work")
    p.add_argument("audio", nargs="+")
    p.add_argument("--qiraat", default="hafs", type=lambda s: s.split(","))
    p.add_argument("--phases", default="1234567", help="empty to run only the whole pipeline")
    p.add_argument("--threads", default="2", help="ONNX threads for the whole pipeline, both sides")
    p.add_argument("--jobs", default=2, type=int, help="recordings at a time")
    p.add_argument("--bin", default=os.path.join(ROOT, "target", "release"))
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    python_dir = os.path.abspath(a.python_dir)
    env = {
        **os.environ,
        "QRTT_PY_DIR": python_dir,
        "QRTT_DATA": os.path.join(python_dir, "data"),
        "ORT_DYLIB_PATH": onnxruntime_library(),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    env.setdefault("NUMBA_CACHE_DIR", os.path.abspath(os.path.join(a.work, "numba")))
    good = True
    with ThreadPoolExecutor(a.jobs) as pool:
        for ok, lines in pool.map(lambda f: recording(os.path.abspath(f), a, env), a.audio):
            good &= ok
            print("\n".join(lines), flush=True)
    print("ALL EXACT" if good else "DIFFERENCES FOUND")
    sys.exit(not good)


main()
