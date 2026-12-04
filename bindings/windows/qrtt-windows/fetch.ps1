# Downloads the models and reference data into .\data (about 96 MB). Safe to re-run.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$data = Join-Path $here "data"
New-Item -ItemType Directory -Force -Path (Join-Path $data "onnx"), (Join-Path $data "mappings") | Out-Null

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
  Write-Host "fetching silero vad"
  Invoke-WebRequest "https://raw.githubusercontent.com/snakers4/silero-vad/1e261b036686cd0017d500ee96acd1c4ba572a9d/src/silero_vad/data/silero_vad_half.onnx" -OutFile $vad
}
$zip = Join-Path $data "onnx/zipformer_p_arabic_v3.int8.onnx"
if (-not (Test-Path $zip)) {
  Write-Host "fetching zipformer model (69 MB)"
  Invoke-WebRequest "https://github.com/Iam-Muslim/Natlu/releases/download/models-latest/zipformer_p_arabic_v3.int8.onnx" -OutFile $zip
}

# The ONNX Runtime DLL is included. If it is missing (e.g. a git checkout of the
# repo, which does not commit binaries), restore the exact pinned version.
$ort = Join-Path $here "onnxruntime.dll"
if (-not (Test-Path $ort)) {
  Write-Host "fetching ONNX Runtime 1.23.2 (win-x64)"
  $whl = Join-Path $env:TEMP "ort-1.23.2-win.whl"
  Invoke-WebRequest "https://files.pythonhosted.org/packages/c0/b4/569d298f9fc4d286c11c45e85d9ffa9e877af12ace98af8cab52396e8f46/onnxruntime-1.23.2-cp312-cp312-win_amd64.whl" -OutFile $whl
  $z = Join-Path $env:TEMP "ort-1.23.2-win.zip"
  Copy-Item $whl $z -Force
  $x = Join-Path $env:TEMP "ort-1.23.2-win"
  if (Test-Path $x) { Remove-Item -Recurse -Force $x }
  Expand-Archive $z -DestinationPath $x -Force
  Copy-Item (Join-Path $x "onnxruntime\capi\onnxruntime.dll") $ort -Force
  Write-Host "onnxruntime.dll restored"
}

Write-Host "done - data is in $data"
