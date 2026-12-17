# F2 - Word embeddings

Each post = average of its word vectors (100 numbers).
Word2Vec trained on train only (window 5, min_count 3, 10 epochs, seed 42, 1 thread).
GloVe: pretrained `glove-wiki-gigaword-100`; our special tokens mapped to url/email/phone/money.

## Out-of-vocabulary share

| split | w2v_cbow | w2v_skipgram | glove |
|---|---|---|---|
| train | 1.2% | 1.2% | 2.9% |
| val | 1.6% | 1.6% | 2.9% |
| test | 1.7% | 1.7% | 2.9% |
| llm_original_subset | 2.5% | 2.5% | 2.8% |
| llm_rewritten | 2.7% | 2.7% | 2.4% |

## Quick comparison on validation (scaled LR, not tuned)

| embedding | fraud F1 | PR-AUC |
|---|---|---|
| w2v_cbow | 0.353 | 0.432 |
| w2v_skipgram | 0.374 | 0.451 |
| glove | 0.285 | 0.333 |

Baseline to beat: TF-IDF + LR, val fraud F1 0.893 (reports/lr_baseline.md).
