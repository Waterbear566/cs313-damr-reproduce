# DCdetector – E3b Baseline

Paper: *DCdetector: Dual Attention Contrastive Representation Learning
for Time Series Anomaly Detection* (KDD 2023).

Official repository:
https://github.com/DAMO-DI-ML/KDD2023-DCdetector

The E3b runner imports the original DCdetector architecture and
association-learning components from `_original_source`.

The runner adapts the original implementation to the DAMR experiment
protocol:
- 60-step windows and stride 10.
- 20% validation split.
- Validation-only threshold selection.
- Window-level evaluation.
- No point adjustment.
- Three random seeds: 16, 17, 18.

The original source is preserved under `_original_source`.
Any changes to device handling, scoring, or data processing are
documented as compatibility adaptations.

This is an official-source-based adaptation, not a claim of
bit-for-bit reproduction of the original experimental pipeline.
