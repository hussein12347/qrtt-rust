#!/usr/bin/env bash
# Downloads what running the engine from source needs: the reference data, the Silero
# VAD model, the CTC model and ONNX Runtime 1.23.2. About 120 MB, into ./data and ./lib.
# Safe to re-run: files that are already there are left alone.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
D=data
mkdir -p "$D/onnx" "$D/mappings" lib
R=https://raw.githubusercontent.com/Iam-Muslim/QuranReciteToText/HEAD/data
get() { [ -s "$2" ] || { echo "fetching $2"; curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }

for f in ordered_quran_phonemes.json ph_index.npy ref_norm_ph.txt surah_info.json onnx/tokens.txt; do
  get "$R/$f" "$D/$f"
done
for m in bazzi dimashqi duri madani-first qaloon qunbul susi warsh; do
  get "$R/mappings/$m-to-hafs.json" "$D/mappings/$m-to-hafs.json"
done
get https://raw.githubusercontent.com/snakers4/silero-vad/1e261b036686cd0017d500ee96acd1c4ba572a9d/src/silero_vad/data/silero_vad_half.onnx "$D/onnx/silero_vad_half.onnx"
get https://github.com/Iam-Muslim/Natlu/releases/download/models-latest/zipformer_p_arabic_v3.int8.onnx "$D/onnx/zipformer_p_arabic_v3.int8.onnx"

if [ ! -s lib/libonnxruntime.so.1.23.2 ]; then
  echo "fetching ONNX Runtime 1.23.2 (from the PyPI wheel)"
  python3 - <<'PY'
import io, json, urllib.request, zipfile
j = json.load(urllib.request.urlopen("https://pypi.org/pypi/onnxruntime/1.23.2/json"))
u = next(f["url"] for f in j["urls"]
         if "manylinux" in f["filename"] and "x86_64" in f["filename"] and f["filename"].endswith(".whl"))
z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(u).read()))
n = next(n for n in z.namelist() if n.endswith("capi/libonnxruntime.so.1.23.2"))
open("lib/libonnxruntime.so.1.23.2", "wb").write(z.read(n))
PY
fi
echo "done"
