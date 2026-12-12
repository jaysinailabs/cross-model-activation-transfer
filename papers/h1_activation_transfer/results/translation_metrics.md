# Translation Metrics

These are archived reconstruction diagnostics for Pythia-160M to Pythia-410M.
The [M6 training summary](../appendix/translation_quality.md) reports a linear
layer trained against L2-normalized receiver states. The implementation uses
a learned bias. The scoring split and granularity are undocumented.
The paper repository omits the original checkpoints and scoring script.
Downstream metrics come from the clean-eval predictions.

| Direction | Seed | R2(norm) | Cosine(norm) | R2(raw) | Cosine(raw) | Val loss reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fwd | 42 | 0.881843 | 0.973414 | 0.031291 | 0.850938 | 85.37% |
| fwd | 123 | 0.882449 | 0.973525 | 0.030759 | 0.835464 | 84.78% |
| fwd | 456 | 0.884028 | 0.973639 | 0.032357 | 0.840831 | 84.57% |
| fwd mean | - | 0.882773 | 0.973526 | 0.031469 | 0.842411 | 84.91% |
