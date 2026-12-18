# Team 08 (Twelve Labs) — The Doorbell That Reads Your Hand

**AI255TBD Edge AI | Modules 3 and 4 | Assignments 3 and 4**

**Team** — Dhruv Kumar, Aarush Luthra, Abhinav Vats and Manas Singh Rajput.

A laptop streams synthetic six-axis motion windows over native USB to an ESP32-S3-DevKitC-1 N16R8. The board runs inference and returns predictions for six gestures: idle, wave, circle, shake, knock and tilt. We compare post-training quantisation (PTQ) with quantisation-aware training (QAT), then measure how weight placement and inference kernels affect latency.

## The submission

| What | Where |
| --- | --- |
| Final report, Q1–Q13, LLM log and team contributions | [TEAM08_REPORT.pdf](TEAM08_REPORT.pdf) |
| Executed notebook, training and quantisation | [doorbell_gesture.ipynb](doorbell_gesture.ipynb) |
| Trained model exports | [Float](model_float.npz) · [PTQ8](model_ptq8.npz) · [PTQ2](model_ptq2.npz) · [QAT2](model_qat2.npz) |
| Primary board results | [Float](results_float.json) · [PTQ8](results_ptq8.json) · [PTQ2](results_ptq2.json) · [QAT2](results_qat2.json) |
| Sketches used for board measurements | [Float](deployment/float/doorbell_gesture/) · [PTQ8](deployment/ptq8/doorbell_gesture/) · [PTQ2](deployment/ptq2/doorbell_gesture/) · [QAT2](deployment/qat2/doorbell_gesture/) |

## Our design in one line

50 Hz · 100 samples × 6 axes per window · 600 training windows / 120 held-out windows · 600 → 64 → 32 → 6 MLP · native USB · ESP32-S3 inference · flash, SRAM and PSRAM benchmarks.

## Key results

Selected **primary board** measurements. Accuracy is over 120 held-out windows. Latencies are mean inference times in microseconds. Bytes count stored weights and biases.

| Model | Placement | Kernel | Accuracy | Bytes | Warm (µs) | Cold (µs) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `float` | SRAM | c | 97.50% | 162,968 | 2,241.61 | 2,244.14 |
| `ptq8` | SRAM | c | 95.83% | 41,048 | 3,266.49 | 3,269.53 |
| `ptq8` | SRAM | simd | 96.67% | 41,048 | 638.12 | 640.45 |
| `ptq2` | SRAM | c | 44.17% | 41,048 | 3,265.73 | 3,268.93 |
| `qat2` | SRAM | c | 90.00% | 41,048 | 3,265.07 | 3,268.15 |
| `qat2` | SRAM | simd | 87.50% | 41,048 | 638.10 | 640.53 |

- **Training with rounding recovered accuracy.** With the same plain C kernel, PTQ2 got 53/120 and QAT2 got 108/120.
- **PTQ8 host and board checks.** PTQ8 agreed with float on 118/120 windows (98.3%). Board plain C matched host integer predictions on 120/120. ESP-NN differed on one window (zero-based index 57), predicting class 4 instead of 3. The true class was 4, so the counts were 115/120 for plain C and 116/120 for ESP-NN. A one-window difference on this test set is too small to establish an accuracy gain.
- **Deployment choice.** PTQ8 in SRAM with SIMD scored 116/120 and took about 0.64 ms per inference. It ran about 5.12× faster than plain C PTQ8 in SRAM on the primary warm run. The float baseline scored 117/120 with roughly four times the parameter storage.
- **Storage.** The two-bit models use one byte per weight on this firmware. Their packed size is theoretical.

Supporting records include the [precision sweep](precision_comparison.csv), [host/board agreement](task6_agreement.csv), [placement timings](task7_memory.csv), [kernel comparison](task8_kernels.csv) and [deployment verdict](task9_verdict.csv). Each [deployment folder](deployment/) records the primary and repeat runs.

## Arduino IDE settings

| Setting | Value |
| --- | --- |
| Board | ESP32S3 Dev Module |
| Flash / PSRAM | 16 MB flash / OPI PSRAM |
| USB Mode | Hardware CDC and JTAG |
| USB CDC On Boot | Enabled |
| Port | Native USB port shown by the port listing |

The root [doorbell_gesture sketch](doorbell_gesture/) contains the starter demo model. To reproduce a trained-model measurement, open the model-specific sketch linked above. [board_link.py](board_link.py) paces native USB writes in 64-byte chunks to give the board time to drain its receive queue.

## Running it

### Reproduce the host experiment

From the repository root, use Python 3.11. The notebook execution updates notebook outputs and regenerated artifacts.

```powershell
python -m venv .venv
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m pip install -r requirements.txt
& $py -m nbconvert --to notebook --execute --inplace doorbell_gesture.ipynb --ExecutePreprocessor.timeout=600
```

### Run a board benchmark

Upload the desired model-specific sketch from Arduino IDE, then close Serial Monitor. The example below checks PTQ8 and runs the benchmark in a new directory so the submission results stay intact. Change `ptq8` to the name of the sketch you upload.

```powershell
$project = (Get-Location).Path
& $py board_link.py ports
$port = & $py find_board.py --model ptq8
if ($LASTEXITCODE -ne 0) { throw "Could not verify the PTQ8 board" }
& $py board_link.py --port $port info

$run = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid()))
Push-Location $run.FullName
try {
    & $py -u "$project/run_on_board.py" --team 8 --port $port
} finally {
    Pop-Location
}
$run.FullName
```

The runner tests 120 windows, measures warm and cold inference, and writes `results_ptq8.json` in the new directory.

### Deployment and troubleshooting

Use a data cable on the native USB port and close Arduino Serial Monitor before running the Python tools. The recorded firmware used Arduino-ESP32 core 3.3.12 with bundled ESP-NN.

- **Build without uploading.** From PowerShell 7, run `pwsh -File ./deploy.ps1 -Model ptq8 -Python $py -BuildOnly`. Use `-ArduinoCli <path>` if the CLI is installed in a custom location. Use the manual benchmark steps above for a fresh run against the submitted firmware.
- **Windows denies serial access.** Close Serial Monitor and any other serial tools, reconnect native USB, and run the port listing again in ordinary PowerShell.
- **The board reports the wrong model.** Upload the sketch from the matching model folder under `deployment/`, then run the model check again. Windows can assign a different COM port after uploading.
- **PSRAM reports zero.** Select OPI PSRAM in Arduino IDE and re-upload. Verify INFO reports 8 MB on the N16R8 board before running placement tests.
- **The upload cannot connect.** Check the selected port and cable. If needed, hold BOOT, tap RESET, release BOOT, and retry.
- **The compiler reports Illegal System DLL Relocation.** Try Verify in Arduino IDE outside the managed shell. If it still fails there, check the ESP32 core installation in Boards Manager.

### Regenerate the report

```powershell
& $py -m pip install reportlab
& $py build_report.py
```

## Code by task

| File | What it does |
| --- | --- |
| [team_motion.py](team_motion.py) | Generates deterministic motion windows and train/test splits |
| [doorbell_gesture.ipynb](doorbell_gesture.ipynb) | Trains the float baseline, sweeps PTQ and QAT precision, and compares results |
| [export_model.py](export_model.py) | Converts a model export into the firmware header |
| [find_board.py](find_board.py) and [board_link.py](board_link.py) | Find the native USB board and handle serial commands and frames |
| [run_on_board.py](run_on_board.py) | Collects test predictions and memory/kernel timings |
| [analyze_board.py](analyze_board.py) | Summarises hardware evidence into tables and plots |
| [build_report.py](build_report.py) | Builds the PDF from the notebook and saved evidence |
