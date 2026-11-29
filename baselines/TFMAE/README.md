# TFMAE – E3b adapter

Paper: *Temporal-Frequency Masked Autoencoders for Time Series Anomaly Detection* (ICDE 2024). Official project: https://github.com/LMissher/TFMAE

This folder is an independent compact paper-guided adapter implementing temporal masking, frequency-domain masking, dual transformer encoders and a joint reconstruction/alignment objective. It is **not a line-by-line reproduction** of the authors' implementation. Use `variant=paper_adapted` and disclose this distinction.

Uses the shared 60/10 window protocol, `common.data.load_split` and `common.results.record_epoch`; no test-based threshold or point adjustment.

Smoke test:
```powershell
python baselines/TFMAE/run.py --dataset PSM --data_path DAMR/data/psm --seed 16 --device cpu --epochs 1 --batch_size 8 --d_model 32 --exp E3b
```
