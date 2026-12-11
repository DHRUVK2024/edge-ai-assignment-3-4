# LLM interaction log

The Team 08 request asked for forecasts before the PTQ and hardware experiments, and for an explanation of the straight-through estimator.

- PTQ forecast, recorded before execution: 8-bit PTQ should stay close to the float baseline. The greatest loss is expected at 2 bits because the weights only have three representable levels.
- Hardware forecast, recorded before execution: internal SRAM should be less sensitive to cache state. Cold flash and PSRAM should pay more for cache misses. SIMD should accelerate the quantised hidden layers. Input normalisation and the final layer will limit whole-model speed-up.
- STE explanation: the forward value of x + (q - x).detach() is q, up to float arithmetic. Autograd treats the detached term as a constant, so the derivative with respect to x is one.

## Observed troubleshooting

- Arduino CLI initially searched a sandbox-local Arduino15 directory and listed no platforms. Pointing its data directory to the existing Arduino15 installation revealed Espressif core 3.3.12 and the S3 board options.
- The demo compile then reached the Xtensa toolchain. Both the target compiler wrapper and generic compiler failed at process startup with Windows “Illegal System DLL Relocation.” The demo build attempt is in demo-build-attempt.log.
- Windows enumerated a native Espressif USB device. The normal 921600-baud protocol attempt failed at port open with Windows access denied. A repeat after the team closed serial applications and reconnected USB reproduced the failure. A verification attempt in ordinary PowerShell was requested.
- Initial dependency resolution failed under restricted network access. The user enabled network access and the CPU PyTorch wheel downloaded from the PyTorch repository.
- After enabling OPI PSRAM, the demo probe passed in ordinary PowerShell. The first STREAM run returned an early summary before prediction zero. The hardware CDC implementation has a 256-byte RX queue and a window frame contains 1,213 bytes. The host now sends paced 64-byte chunks and prints the board summary on early termination. A host regression verified identical frame bytes. Physical retry pending.
- Physical demo retry succeeded after pacing USB frames. demo-check/results_demo.json records Team 8, 120 predictions per kernel, identical class predictions across kernels, and all 18 placement/kernel/cache measurements.
- Final audit confirmed 8 hardware runs, 120 timing rows and 120/120 host versus plain C agreement in every run. PTQ8 in SRAM with SIMD achieved 116/120 and the slower repeat mean cold latency was 640.6 us. The initial PTQ forecast did not anticipate the non-monotonic accuracies at intermediate precisions.

## Actual prompt excerpts and forecast check

- The assignment request asked: “Before measuring, record an LLM prediction of how accuracy may change as precision decreases.” The forecast placed the largest loss at 2 bits. PTQ2 measured 44.2%, but the curve was non-monotonic: PTQ4 reached 97.5% against PTQ8 at 95.8%.
- The user asked: “what is tis deployment recommendation that u are givjng here ?” Codex explained the measured trade-off between the fastest accurate integer configuration and float, including the one-window tolerance.
- Before board measurements Codex wrote: “Cold flash and PSRAM should pay more for cache misses.” That overstated the observed cold penalty. For float plain C, cold minus warm was 3.62 us in flash and 0.96 us in PSRAM. Warm placement itself had a much larger effect. The 32 KiB data cache is smaller than either model payload, which plausibly limits reuse across passes.
- Codex used PowerShell, Python, NumPy, PyTorch and the original exporter for host checks. The team ran the physical uploads and benchmarks in ordinary PowerShell. The audit revision used existing result files and model hashes.
