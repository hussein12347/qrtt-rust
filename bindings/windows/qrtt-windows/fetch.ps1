# Downloads the CTC model (72.7 MB) into .\data\onnx. Everything else is already here.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$dst = Join-Path $here "data\onnx\zipformer_p_arabic_v3.int8.onnx"
if (Test-Path $dst) { Write-Host "model already present"; exit 0 }
New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
Write-Host "downloading the CTC model (72.7 MB)"
Invoke-WebRequest "https://github.com/Iam-Muslim/Natlu/releases/download/models-latest/zipformer_p_arabic_v3.int8.onnx" -OutFile "$dst.part"
Move-Item "$dst.part" $dst -Force
Write-Host "done - model is at $dst"
