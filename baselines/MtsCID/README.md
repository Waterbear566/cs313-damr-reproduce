# MtsCID – E3b Baseline

Paper: *Multivariate Time Series Anomaly Detection by Capturing
Coarse-Grained Intra- and Inter-Variate Dependencies*.

Official source is preserved under `_original_source`.

The E3b runner imports `TransformerVar`, `GatheringLoss`,
`EntropyLoss`, and `PolynomialDecayLR` from the original source.

Adaptations to the DAMR protocol:
- 60-step windows and stride 10.
- 20% validation split.
- Validation-only threshold selection.
- Window-level evaluation.
- No point adjustment.
- Three random seeds: 16, 17, 18.

The branch dimension configuration is explicitly recorded in
`run.py`. The runner uses `d_model=input_c` with the upstream
`first` matching configuration to preserve compatible dimensions.

This is an official-source-based adaptation, not a claim of
bit-for-bit reproduction of the original experimental pipeline.
