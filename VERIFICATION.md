# Team 08 final verification

| Requirement | Status | Evidence and test result |
|---|---|---|
| Team and starter files | Verified | TEAMS.csv identifies Twelve Labs. The supplied README (8).md is preserved as README.md. |
| Environment and demo | Verified | Python package versions in requirements.txt. Espressif core 3.3.12 with bundled ESP-NN, CLI 1.5.1 and ESP32-S3 with 16 MB flash and 8 MB OPI PSRAM. demo-check/results_demo.json contains all 18 configurations. |
| Task 1, sensor data | Verified | Executed notebook and gestures.png. Both splits regenerated identically, 600 train and 120 test int16 windows, balanced across six gestures. |
| Task 2, float | Verified | model_float.npz and host_metrics.json. Held-out accuracy 117/120. Four-byte parameters use 162,968 bytes. |
| Task 3, quantisation | Verified | Notebook checks for int32 accumulation, scales, bias, rounding, clipping and class predictions. PTQ8 agreed with float on 118/120 windows on the host. |
| Task 4, PTQ | Verified | All five precisions measured on identical held-out examples. precision_comparison.csv includes byte counts and LLM_LOG.md records pre-measurement predictions. |
| Task 5, QAT | Verified | STE gradient test and independent training rerun passed. PTQ2 and QAT2 achieved 53/120 and 108/120 respectively on the host. See ptq_vs_qat.png. |
| Task 6, deployment | Verified | Four exported NPZs, firmware images and uploaded sketches. Each deployment folder holds SHA-256 manifest, compile/upload log, INFO output and two physical runs. See task6_agreement.csv, host-verification.log and hardware-verification.log. |
| Task 7, placement | Verified | task7_memory.csv and placement.png. Flash/SRAM/PSRAM tested with 200 warm and 100 cold trials per configuration and two independent runs. |
| Task 8, kernels | Verified | task8_kernels.csv, both runs, and model-level tables in PDF. Each speed-up uses plain C in the same placement and cache state. |
| Task 9, verdict | Verified | task9_verdict.csv, verdict.png and Q13 in the PDF. Accuracy and latency are paired for the actual kernel. |
| PDF, notebook and evidence | Delivered | Team08_Report.pdf, executed notebook, all four trained NPZs, four primary results files and repeat evidence. |
| Contribution breakdown | Deferred | Team asked to leave this pending. Speaking roles in DEMO.md are proposed video segments. |
| Video and submission | Pending team | Record 3–5 minutes, each member speaking, showing PTQ2 and QAT2 INFO and runner completion. Share video on Drive, obtain approval before GitHub publication and submit via Classroom form by the README deadline. |
