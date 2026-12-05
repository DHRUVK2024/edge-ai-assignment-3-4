# Final verification

Team 08 | Twelve Labs | Assignment 3 and 4

| Requirement | Status | Evidence and test result |
| --- | --- | --- |
| Starter inventory and Team 08 | Verified | README.md and TEAMS.csv. All nine expected starter files were supplied. The source README was named README (8).md. |
| Environment | Host verified | Python 3.11.9, CPU PyTorch 2.15.0, requirements.txt. The workspace venv provides PyTorch and used compatible preinstalled Jupyter, NumPy, Matplotlib and PySerial packages for the recorded run. Arduino CLI 1.5.1 and Espressif core 3.3.12 were identified, along with ESP-NN declarations and library. Firmware compatibility remains unverified by build. |
| 1. Sensor | Verified | Executed notebook and gestures.png. 600 training and 120 test int16 windows, 100 samples each, 6 axes, 50 Hz. Both splits balanced and regenerated identically. |
| 2. Float | Verified | model_float.npz and host_metrics.json. 117/120 correct, 40,742 parameters, 162,968 weight-and-bias bytes. Reloaded scores match exactly. |
| 3. Quantiser | Verified on host | Executed notebook. Original checks and added rounding, clipping, scales, bias, and accumulator checks passed. PTQ8 agrees with float on 118/120 cases. Physical C comparison pending. |
| 4. PTQ | Verified | precision_comparison.csv, LLM_LOG.md and PTQ NPZs. All five runs used the same 120 held-out windows. Theoretical packed and stored bytes reported separately. |
| 5. QAT | Verified | Executed notebook, ptq_vs_qat.png and model_qat2.npz. STE gradient check passed. QAT2 improved from 53/120 to 108/120. |
| Export and reproducibility | Verified | host-verification.log and deployment folders. Exporter accepted all four models. A fresh notebook run reproduced all four NPZs byte for byte. Each deployment folder contains the exported header and sketch snapshot. |
| 6. Demo and board deployment | Partially verified | Demo, float and PTQ8 succeeded in ordinary PowerShell. Float and PTQ8 each have verified uploads, INFO and two runs. PTQ2 and QAT2 hardware results pending. |
| 7. Memory analysis | Float and PTQ8 measured | Original board runner and analyze_board.py. Physical allocation, warm/cold min/mean/max, repeats and placement plot are available for float and PTQ8. PTQ2 and QAT2 pending. |
| 8. Kernel analysis | Float and PTQ8 measured | Original board runner and analyze_board.py. Physical ANSI/SIMD/C latency, agreement and speed-up are available for float and PTQ8. PTQ2 and QAT2 pending. Float supports plain C only. |
| 9. Verdict | Partial | Notebook and figures include float and PTQ8 board results. Full comparison awaits PTQ2 and QAT2. |
| Report and demo guide | Interim | PDF and notebook include available hardware measurements. Team contributions deferred. |
| Submission | Manual and pending | Local Git repository initialized. GitHub push requires authorization, and the team must record and share the video and submit the Classroom form. |

