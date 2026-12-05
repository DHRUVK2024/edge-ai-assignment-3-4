# Four-person demonstration, 3–5 minutes

Preflight both builds and start with PTQ2 installed. Rehearse the upload and both serial commands. Capture each benchmark through completion. If runtime exceeds the video budget, show a time-lapse of the wait with the live start and completion visible. Proposed speaking order is for the demo only.

| Time | Speaker | Camera and script |
| --- | --- | --- |
| 0:00–0:40 | Aarush Luthra | Show connected DevKit and native USB. “This is Team 08, Twelve Labs. The doorbell classifies six motions from a two-second window. We use controlled synthetic accelerometer and gyroscope readings and stream the held-out windows to the ESP32-S3.” |
| 0:40–1:45 | Abhinav Vats | Show PTQ2 INFO and start the runner. “PTQ2 rounds trained weights to three values, minus one, zero and plus one, with a scale per matrix. The board stores each weight in an int8 slot. Here is INFO identifying PTQ2 and the runner processing 120 held-out windows.” Show completion and save the output separately from primary evidence. |
| 1:45–3:00 | Dhruv Kumar | Upload QAT2 and show its INFO and runner completion. “Quantisation-aware training exposes the float weights to rounding during fine-tuning. A straight-through gradient lets the underlying weights update. This is the QAT2 firmware, and it processes the same windows as PTQ2.” |
| 3:00–4:30 | Manas Singh Rajput | Show measured placement and kernel plots when available. “We copy the parameters between flash, SRAM and PSRAM, and measure warm and cold runs. We compare plain C, ESP-NN ANSI and SIMD within the same placement. The final choice depends on accuracy, memory fit and measured latency.” Read the measured deployment choice from the final report. |

## Live commands

Set `$py` as in HARDWARE.md and run from the repository root. Use separate recording folders and archive the JSONs written there to preserve primary evidence.

```powershell
$port = & $py find_board.py --model ptq2
& $py board_link.py --port $port info
New-Item -ItemType Directory -Force demo-recording/ptq2
Push-Location demo-recording/ptq2
& $py ../../run_on_board.py --team 8 --port $port
Pop-Location
```

Upload the preserved QAT2 sketch via Arduino IDE, re-resolve the port with `find_board.py --model qat2`, and repeat with a separate `demo-recording/qat2` folder. Use the troubleshooting steps in HARDWARE.md.

## Viva

- **Why 600 inputs?** 100 time samples by six axes. At 50 Hz the window covers two seconds.
- **Why fit normalisation on training only?** It avoids learning test-set information and reproduces the deployed transformation.
- **What is a quantisation scale?** The real-valued step represented by one integer unit. Symmetric quantisation uses zero point zero.
- **Why use a 32-bit accumulator and bias?** Hundreds of products are summed, and the bias must be in product units.
- **How does the STE work?** The forward sees the rounded value. Detaching the correction leaves derivative one in autograd.
- **Why can warm and cold differ?** A subsequent pass can reuse cached weights. The cold experiment reads an eviction buffer before timing.
- **Why can C and ESP-NN disagree?** Their requantisation rounds differently, which can move a borderline logit across a decision.
- **Does 2-bit imply 4× less memory than int8?** That applies to packed weights. This firmware stores a byte per weight.
