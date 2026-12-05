[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('demo','float','ptq8','ptq2','qat2')][string]$Model,
    [string]$Python = 'python',
    [string]$ArduinoCli = 'arduino-cli',
    [switch]$BuildOnly
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:PYTHONDONTWRITEBYTECODE = '1'
if ($Python -ne 'python') { $Python = (Get-Command $Python).Source }
if ($ArduinoCli -eq 'arduino-cli' -and -not (Get-Command $ArduinoCli -ErrorAction SilentlyContinue)) {
    $ArduinoCli = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Programs/Arduino IDE/resources/app/lib/backend/resources/arduino-cli.exe'
}
$ArduinoCli = (Get-Command $ArduinoCli).Source
$fqbn = 'esp32:esp32:esp32s3:CDCOnBoot=cdc,PSRAM=opi,FlashSize=16M,USBMode=hwcdc'
Push-Location $PSScriptRoot
try {
    $evidence = Join-Path (Get-Location).Path "deployment/$Model"
    $sketch = Join-Path $evidence 'doorbell_gesture'
    $build = Join-Path $evidence 'build'
    New-Item -ItemType Directory -Force $sketch, $build | Out-Null
    if (-not (Test-Path "$build/doorbell_gesture.ino.bin")) {
        Copy-Item doorbell_gesture/*.ino,doorbell_gesture/*.h $sketch
        if ($Model -ne 'demo') { & $Python export_model.py "model_$Model.npz" --out "$sketch/model.h" }
        & $ArduinoCli compile -b $fqbn --build-path $build $sketch 2>&1 | Tee-Object "$evidence/compile.log"
        $files = @("$sketch/doorbell_gesture.ino", "$sketch/mlp.h", "$sketch/model.h", "$build/doorbell_gesture.ino.bin")
        if ($Model -ne 'demo') { $files += (Resolve-Path "model_$Model.npz").Path }
        Get-FileHash -Algorithm SHA256 $files | Select-Object Hash,@{n='File';e={Resolve-Path -Relative $_.Path}} |
            Export-Csv -NoTypeInformation "$evidence/sha256.csv"
    }
    if ($BuildOnly) { return }
    foreach ($hash in (Import-Csv "$evidence/sha256.csv")) {
        if ((Get-FileHash $hash.File).Hash -ne $hash.Hash) { throw "Changed artifact $($hash.File). Rebuild into a fresh evidence directory." }
    }

    $port = & $Python find_board.py --usb-only
    $port | Set-Content "$evidence/upload-port.txt"
    & $ArduinoCli upload -b $fqbn --port $port --input-dir $build $sketch 2>&1 | Tee-Object "$evidence/upload.log"
    Start-Sleep -Seconds 3
    $verified = & $Python find_board.py --model $Model
    & $Python board_link.py --port $verified info | Tee-Object "$evidence/info.txt"
    if ($Model -eq 'demo') { $runs = @('demo') } else { $runs = @('primary','repeat') }
    foreach ($run in $runs) {
        $folder = Join-Path $evidence $run
        New-Item -ItemType Directory -Force $folder | Out-Null
        if (Test-Path "$folder/results_$Model.json") { throw "Run exists in $folder. Preserve it before retrying." }
        Push-Location $folder
        try {
            & $Python -u "$PSScriptRoot/run_on_board.py" --team 8 --port $verified 2>&1 | Tee-Object 'terminal.log'
        } finally { Pop-Location }
        if ($run -eq 'primary') {
            Copy-Item "$folder/results_$Model.json" "results_$Model.json"
        }
    }
} finally { Pop-Location }
