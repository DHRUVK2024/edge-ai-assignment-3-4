# Running the assignment

Team 08 is Twelve Labs. Run commands from this repository root in PowerShell 7. The assignment brief is [ASSIGNMENT.md](ASSIGNMENT.md). The supplied demo remains in the root sketch. Each trained sketch is preserved in its own deployment folder.

## Python

Use Python 3.11 for the recorded environment. Use `python -m venv .venv`, then:

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m pip install -r requirements.txt
& $py -m nbconvert --to notebook --execute --inplace doorbell_gesture.ipynb --ExecutePreprocessor.timeout=600
```

The notebook writes all four NPZs and computes host metrics. Keep final runs associated with the exact model hashes. Re-execute after importing the four primary hardware JSON files and verify that model hashes match. Retain repeat runs separately.

## ESP32-S3

Use the ESP32-S3-DevKitC-1 N16R8 with a data cable connected to the native USB port. In Arduino IDE 2 choose **ESP32S3 Dev Module**, **USB Mode → Hardware CDC and JTAG**, **USB CDC On Boot → Enabled**, **PSRAM → OPI PSRAM**, **Flash Size → 16MB (128Mb)**, and the detected port. The examined installation has Espressif core 3.3.12 and its bundled ESP-NN headers. Use the version that successfully built your recorded firmware.

```powershell
& $py board_link.py ports
$port = & $py find_board.py --model demo
& $py board_link.py --port $port send PING
& $py board_link.py --port $port info
pwsh -File ./deploy.ps1 -Model demo -Python $py
foreach ($model in 'float','ptq8','ptq2','qat2') {
    pwsh -File ./deploy.ps1 -Model $model -Python $py
    if ($LASTEXITCODE -ne 0) { break }
}
```

If the board currently runs other firmware, start with the deploy command for demo and verify PONG and INFO afterward. The CLI wrapper builds, uploads, verifies INFO and records the original runner's standard 200 warm and 100 cold trials. It keeps a primary and repeat per model. Use `-BuildOnly` to stop before USB access. Add `-ArduinoCli <path>` for a nonstandard installation. The sketch is compiled once per deployment folder and checked against the recorded hashes before upload.

For a manual IDE upload, use `& $py export_model.py model_ptq2.npz --out deployment/ptq2/doorbell_gesture/model.h` after copying the starter sketch files into that folder, then open that folder's .ino. Verify with `& $py find_board.py --model ptq2`, `& $py board_link.py --port $port info`, and run `& $py run_on_board.py --team 8 --port $port`. Archive the JSON before repeating. Do the same for float, ptq8 and qat2, changing both model and folder.

## Troubleshooting

- Access denied on serial. Close Arduino Serial Monitor and all serial tools. Reconnect native USB and list ports again. If the managed shell is denied, run the same commands in ordinary PowerShell. If the serial check still fails there, inspect the port in Device Manager.
- No PONG. Confirm native USB, upload the demo, close Serial Monitor and repeat. If flashing cannot connect, hold BOOT, tap RESET and then release BOOT before retrying.
- Compiler reports Illegal System DLL Relocation. Try Verify in Arduino IDE outside the managed shell. If it also fails there, repair the Espressif core installation through Boards Manager and record the version and error.
- Cold benchmark reports missing PSRAM. Verify INFO reports nonzero PSRAM consistent with the 8 MB variant and recheck the OPI setting. A legitimate SRAM allocation failure belongs in the results.
- Wrong model in INFO. Check the header and sketch path, re-upload and resolve the port again. Avoid recording a mismatched run.
- Board C predicts a different class. Verify NPZ hash, sketch hash, model name, team, order, normalisation and requantisation. Rerun after fixing the root cause.
