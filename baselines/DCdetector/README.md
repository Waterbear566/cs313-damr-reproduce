# DCdetector – E3b adapter

Paper: *DCdetector: Dual Attention Contrastive Representation Learning for Time Series Anomaly Detection* (KDD 2023). Official project: https://github.com/DAMO-DI-ML/KDD2023-DCdetector

This folder contains a compact, independent paper-guided adapter for the group pipeline. It preserves the dual temporal/variate attention and contrastive representation-learning idea, but is **not a line-by-line reproduction** of the authors' multi-scale DAC implementation. Use `variant=paper_adapted` in result tables and disclose this distinction.

Uses `common.data.load_split`, 60-step windows, step 10, 20% validation and `common.results.record_epoch`; scores are one per test window and thresholding is validation-only.

Smoke test:
```powershell
python baselines/DCdetector/run.py --dataset PSM --data_path DAMR/data/psm --seed 16 --device cpu --epochs 1 --batch_size 8 --d_model 32 --exp E3b
```
