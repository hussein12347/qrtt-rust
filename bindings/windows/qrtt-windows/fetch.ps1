# Downloads the two files this package does not carry: the CTC model (72.7 MB) and
# ONNX Runtime 1.23.2. Safe to re-run.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

$model = Join-Path $here "data\onnx\zipformer_p_arabic_v3.int8.onnx"
if (-not (Test-Path $model)) {
  Write-Host "fetching the CTC model"
  Invoke-WebRequest "https://github.com/Iam-Muslim/Natlu/releases/download/models-latest/zipformer_p_arabic_v3.int8.onnx" -OutFile "$model.part"
  Move-Item "$model.part" $model
}

$ort = Join-Path $here "bin\onnxruntime.dll"
if (-not (Test-Path $ort)) {
  Write-Host "fetching ONNX Runtime 1.23.2 (win-x64)"
  $zip = Join-Path $env:TEMP "qrtt-ort.zip"
  $dir = Join-Path $env:TEMP "qrtt-ort"
  Invoke-WebRequest "https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-win-x64-1.23.2.zip" -OutFile $zip
  Expand-Archive $zip -DestinationPath $dir -Force
  Copy-Item (Join-Path $dir "onnxruntime-win-x64-1.23.2\lib\onnxruntime.dll") $ort
}
Write-Host "done"
