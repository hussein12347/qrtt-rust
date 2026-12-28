"""ffi_check.py LIBRARY DATA_DIR AUDIO PCM_F32 EXPECTED_DIR : drives the C ABI as the mobile bindings do.

EXPECTED_DIR holds the JSON files Python exported for the same recording with 2 threads.
"""

import ctypes, json, os, sys, time

lib_path, data, audio, pcm, want_dir = sys.argv[1:6]
lib = ctypes.CDLL(lib_path)
P, S, F, I = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float, ctypes.c_int32
for name, res, args in [
    ("qrtt_abi_version", I, []),
    ("qrtt_version", S, []),
    ("qrtt_engine_new", P, [S, S, F, I]),
    ("qrtt_engine_free", None, [P]),
    ("qrtt_engine_set", I, [P, S, S]),
    ("qrtt_run_file", P, [P, S]),
    ("qrtt_run_pcm", P, [P, P, ctypes.c_size_t, I]),
    ("qrtt_string_free", None, [P]),
]:
    f = getattr(lib, name)
    f.restype = res
    f.argtypes = args


def take(ptr):
    text = ctypes.string_at(ptr).decode("utf-8")
    lib.qrtt_string_free(ptr)
    return json.loads(text)


def check(label, ok):
    print("ok  " if ok else "FAIL", label)
    check.failed |= not ok


check.failed = False
want = {f: json.load(open(os.path.join(want_dir, f), encoding="utf-8")) for f in os.listdir(want_dir)}
for doc in want.values():
    if "recovery_summary" in doc:
        doc["recovery_summary"].pop("recovery_time_seconds")


def same(reply):
    arts = reply.get("artifacts", {})
    if "recovered_speech.json" in arts:
        arts["recovered_speech.json"]["recovery_summary"].pop("recovery_time_seconds")
    return reply.get("ok") is True and arts == want


print("abi", lib.qrtt_abi_version(), "version", lib.qrtt_version().decode())
e = lib.qrtt_engine_new(data.encode(), b"hafs", 0.0, 0)
t = time.time()
first = take(lib.qrtt_run_file(e, audio.encode()))
t1 = time.time() - t
check("run_file equals Python", same(first))
raw = open(pcm, "rb").read()
t = time.time()
second = take(lib.qrtt_run_pcm(e, raw, len(raw) // 4, 16000))
t2 = time.time() - t
check("run_pcm on the same engine equals Python", same(second))
print(f"     first run {t1:.2f} s, second {t2:.2f} s")
check("unknown setting is refused", lib.qrtt_engine_set(e, b"nope", b"1") == -1)
check("bad value is refused", lib.qrtt_engine_set(e, b"threads", b"0") == -1)
check("letters can be turned off", lib.qrtt_engine_set(e, b"letters", b"0") == 0)
check("no letters in the output", '"letters"' not in json.dumps(take(lib.qrtt_run_pcm(e, raw, len(raw) // 4, 16000))))
check("missing audio file is an error", take(lib.qrtt_run_file(e, b"missing.mp3"))["ok"] is False)
silence = bytes(4 * 16000)
check("one second of silence", take(lib.qrtt_run_pcm(e, silence, 16000, 16000))["ok"] is True)
check("empty audio does not crash", "ok" in take(lib.qrtt_run_pcm(e, b"", 0, 16000)))
lib.qrtt_engine_free(e)
e = lib.qrtt_engine_new(b"no/such/folder", b"hafs", 0.0, 0)
check("missing data folder is an error", take(lib.qrtt_run_pcm(e, raw, len(raw) // 4, 16000))["ok"] is False)
lib.qrtt_engine_free(e)
sys.exit(check.failed)
