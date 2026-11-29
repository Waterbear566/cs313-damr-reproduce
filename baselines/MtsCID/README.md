# MtsCID – E3b adapter

Paper: *Multivariate Time Series Anomaly Detection by Capturing Coarse-Grained Intra- and Inter-Variate Dependencies* (arXiv 2025). Official project: https://github.com/ilwoof/MtsCID

This folder is an independent compact paper-guided adapter with a temporal dependency branch and a variate branch using convolution and sinusoidal prototypes. It is **not a line-by-line reproduction** of the authors' full framework. Use `variant=paper_adapted` and disclose this distinction.

Uses shared 60/10 windows, validation 20%, `common.data.load_split`, `common.results.record_epoch`, and one score per test window.

Smoke test:
```powershell
python baselines/MtsCID/run.py --dataset PSM --data_path DAMR/data/psm --seed 16 --device cpu --epochs 1 --batch_size 8 --d_model 32 --exp E3b
```
