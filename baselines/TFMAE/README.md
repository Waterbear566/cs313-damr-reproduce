# TFMAE – E3b Baseline

Paper: *Temporal-Frequency Masked Autoencoders for Time Series
Anomaly Detection* (ICDE 2024).

Official repository:
https://github.com/LMissher/TFMAE

The E3b runner imports the MTFA model and attention components from
the original source stored in `_original_source`.

The runner adapts the original implementation to the DAMR experiment
protocol:
- 60-step windows and stride 10.
- 20% validation split.
- Validation-only threshold selection.
- Window-level evaluation.
- No point adjustment.
- Three random seeds: 16, 17, 18.

The original source is preserved under `_original_source`.
Protocol-level adaptations are documented separately.

This implementation is an official-source-based adaptation, not a
claim of bit-for-bit reproduction of the original experiments.
