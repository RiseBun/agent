param(
    [string]$HostAddress = "127.0.0.1",
    [int]$Port = 8000,
    [string]$Device = "cpu",
    [string]$BoxThreshold = "0.05",
    [ValidateSet("detect", "semantic")]
    [string]$Mode = "detect",
    [switch]$UseOcr
)

$ErrorActionPreference = "Stop"

$omniRoot = Join-Path $PSScriptRoot "external\OmniParser"
$serverDir = Join-Path $omniRoot "omnitool\omniparserserver"
$python = Join-Path $PSScriptRoot ".omni-env\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    throw "OmniParser conda environment not found: $python"
}
if (-not (Test-Path -LiteralPath $serverDir)) {
    throw "OmniParser server not found. Run: git clone https://github.com/microsoft/OmniParser.git external\OmniParser"
}

$env:PYTHONPATH = $omniRoot
$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot ".runtime\ultralytics"
$env:EASYOCR_MODULE_PATH = Join-Path $PSScriptRoot ".runtime\easyocr"
$env:HF_HOME = Join-Path $PSScriptRoot ".runtime\huggingface"
$env:TRANSFORMERS_CACHE = Join-Path $PSScriptRoot ".runtime\huggingface\transformers"
$env:OMNIPARSER_OCR_ENGINE = "tesseract"
if (-not $env:TESSERACT_CMD) {
    $tesseract = "C:\Program Files\Tesseract-OCR\tesseract.exe"
    if (Test-Path -LiteralPath $tesseract) {
        $env:TESSERACT_CMD = $tesseract
    }
}
New-Item -ItemType Directory -Force -Path $env:YOLO_CONFIG_DIR, $env:EASYOCR_MODULE_PATH, $env:HF_HOME, $env:TRANSFORMERS_CACHE | Out-Null
Push-Location $serverDir
try {
    $argsList = @(
        "omniparserserver.py",
        "--host", $HostAddress,
        "--port", $Port,
        "--device", $Device,
        "--mode", $Mode,
        "--BOX_TRESHOLD", $BoxThreshold,
        "--som_model_path", "..\..\weights\icon_detect\model.pt",
        "--caption_model_name", "florence2",
        "--caption_model_path", "..\..\weights\icon_caption_florence"
    )
    if ($UseOcr) {
        $argsList += "--use_ocr"
    }
    & $python @argsList
}
finally {
    Pop-Location
}
