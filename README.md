# Auditing Answer Containment under Cross-Model Activation Replacement

This repository provides the code, clean evaluation data, and validated result
files for a paper on cross-model activation transfer. The manuscript itself
(arXiv report, technical report, and workshop variants) is not included here;
the paper is available on arXiv.

The audit asks whether replacing a Pythia-410M receiver's hidden states with
translated Pythia-160M states preserves word-boundary answer containment.
Across 396 prompts the baseline rate was 8.84%. Mean containment was 0.25%
after replacement and 0.76% after norm correction. This metric can credit
incidental mentions of the answer. The [M6 training summary](papers/h1_activation_transfer/appendix/translation_quality.md)
describes a single linear layer with L2-normalized receiver states as targets.
Its implementation maps 768 input features to 1024 output features with a
learned bias.

## Repository Contents

- `src/rosetta/`: Python package used by the experiment runners.
- `data/tasks/multi_hop_reasoning/`: source and clean evaluation JSONL files.
- `papers/h1_activation_transfer/protocol/`: documented settings, metric
  definitions, experiment matrix, and runbook.
- `papers/h1_activation_transfer/results/`: validated final result JSON files,
  summaries, pairwise comparisons, and metric-disagreement audit material.
- `papers/h1_activation_transfer/appendix/`, `.../data_audit/`: supporting
  analysis notes and dataset audit material.
- `tests/`: reproducibility and metric/tooling tests for the result artifacts.

## Not Included

The repository deliberately does not include the manuscript sources (paper
drafts, figures, and the arXiv/technical-report/workshop variants), model
weights, trained translation checkpoints, activation tensors, downloaded model
caches, raw WikiText corpus files, virtual environments, or local
browser-rendered HTML previews. The paper is published separately on arXiv; the
rest are large or environment-specific.

## Quick Validation

Install dependencies, then run:

```bash
python -m pip install -r requirements-dev.txt
python -m pip install -e .
python -m pytest tests/test_h1_clean_eval_reproducible.py tests/test_h1_final_tools.py tests/test_m7_scale_corrected.py tests/test_decoding_audit.py
python papers/h1_activation_transfer/scripts/validate_final_results.py
python papers/h1_activation_transfer/scripts/validate_final_results.py \
  --results-dir papers/h1_activation_transfer/results/final \
                papers/h1_activation_transfer/results/final_strict_controls \
  --include-strict-matched \
  --output-dir papers/h1_activation_transfer/results/final_with_strict_controls
python papers/h1_activation_transfer/scripts/equivalence_analysis.py
python papers/h1_activation_transfer/scripts/preservation_analysis.py \
  --results-dir papers/h1_activation_transfer/results/final \
  --results-dir papers/h1_activation_transfer/results/final_strict_controls \
  --out papers/h1_activation_transfer/results/preservation_analysis.json
python papers/h1_activation_transfer/scripts/generate_figures.py
```

The shuffle test in `tests/test_h1_final_tools.py` checks the recorded donor
indices for all three seeds. Each donor is used once within its length group.
Only singleton groups in the full shuffle use their own prompt.

The preservation analysis averages paired differences over runs within each
prompt. Its CSV supplies the 90% intervals in the revised figures. The
archived `final_pairwise_comparisons` files contain the earlier pooled
intervals. The repository does not distribute the original translation
checkpoints or the offline scoring script. The offline scores are recorded
in `papers/h1_activation_transfer/results/translation_metrics.json`.

### Decoding audit

For the post-hoc length split, use the Pythia-410M tokenizer JSON
(revision `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`). From the repository
root, replace the example path with the local file.

```bash
python papers/h1_activation_transfer/scripts/decoding_audit.py --tokenizer-json /path/to/tokenizer.json
```

The audit checks the receiver prompt lengths, then compares the token
trigrams in each space-prefixed gold answer with the full and relay
prompts. The separate immediate-continuation check includes trigrams
crossing the prompt boundary. The script reads archived predictions and
writes `papers/h1_activation_transfer/results/decoding_audit.json`.

## Privacy Note

This staged repository replaces local absolute paths in copied text artifacts
with repository-relative paths where possible, and excludes the manuscript
sources. It is intended as a public code-and-data artifact accompanying the
arXiv paper.
