# Downloads the models, data and ONNX Runtime 1.23.2 into bin\data and lib\. Safe to re-run.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$data = Join-Path $here "bin\data"
$lib  = Join-Path $here "lib"
New-Item -ItemType Directory -Force -Path (Join-Path $data "onnx"), (Join-Path $data "mappings"), $lib | Out-Null

$raw = "https://raw.githubusercontent.com/Iam-Muslim/QuranReciteToText/HEAD/data"
foreach ($f in @("ordered_quran_phonemes.json","ph_index.npy","ref_norm_ph.txt","qpc_hafs.json","surah_info.json","onnx/tokens.txt")) {
  $dst = Join-Path $data $f
  if (-not (Test-Path $dst)) { Write-Host "fetching $f"; Invoke-WebRequest "$raw/$f" -OutFile $dst }
}
foreach ($m in @("bazzi","dimashqi","duri","madani-first","qaloon","qunbul","susi","warsh")) {
  $dst = Join-Path $data "mappings/$m-to-hafs.json"
  if (-not (Test-Path $dst)) { Write-Host "fetching mapping $m"; Invoke-WebRequest "$raw/mappings/$m-to-hafs.json" -OutFile $dst }
}

$vad = Join-Path $data "onnx/silero_vad_half.onnx"
if (-not (Test-Path $vad)) {
  Invoke-WebRequest "https://raw.githubusercontent.com/snakers4/silero-vad/1e261b036686cd0017d500ee96acd1c4ba572a9d/src/silero_vad/data/silero_vad_half.onnx" -OutFile $vad
}
$zip = Join-Path $data "onnx/zipformer_p_arabic_v3.int8.onnx"
if (-not (Test-Path $zip)) {
  Invoke-WebRequest "https://github.com/Iam-Muslim/Natlu/releases/download/models-latest/zipformer_p_arabic_v3.int8.onnx" -OutFile $zip
}

$ort = Join-Path $lib "onnxruntime.dll"
if (-not (Test-Path $ort)) {
  Write-Host "fetching ONNX Runtime 1.23.2 (win-x64)"
  $tmp = Join-Path $env:TEMP "ort-win.zip"
  Invoke-WebRequest "https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-win-x64-1.23.2.zip" -OutFile $tmp
  Expand-Archive $tmp -DestinationPath (Join-Path $env:TEMP "ort-win") -Force
  Copy-Item (Join-Path $env:TEMP "ort-win/onnxruntime-win-x64-1.23.2/lib/onnxruntime.dll") $ort
}
Write-Host "done"
