#!/usr/bin/env bash
# Re-downloads the data assets this package bundles. Run from the package root.
set -euo pipefail
here="$(dirname "$(readlink -f "$0")")/.."
cd "$here"
R=https://raw.githubusercontent.com/Iam-Muslim/QuranReciteToText/HEAD/data
mkdir -p assets/data/onnx assets/data/mappings assets/models
for f in ordered_quran_phonemes.json ph_index.npy ref_norm_ph.txt surah_info.json onnx/tokens.txt; do
  curl -fL --retry 3 -o "assets/data/$f" "$R/$f"
done
for m in bazzi dimashqi duri madani-first qaloon qunbul susi warsh; do
  curl -fL --retry 3 -o "assets/data/mappings/$m-to-hafs.json" "$R/mappings/$m-to-hafs.json"
done
curl -fL --retry 3 -o assets/models/silero_vad_half.onnx \
  https://raw.githubusercontent.com/snakers4/silero-vad/1e261b036686cd0017d500ee96acd1c4ba572a9d/src/silero_vad/data/silero_vad_half.onnx
echo "assets restored"
