# Similarity search

Index: 599 known scams (fake TRAIN posts). Cosine similarity on TF-IDF (same words) or GloVe mean vectors (similar meaning).

## Validation: max similarity to a known scam as a fraud score

| method | ROC-AUC | PR-AUC | val fakes with a near-copy (>= 0.8) | val reals with one |
|---|---|---|---|---|
| tfidf | 0.942 | 0.836 | 48.1% | 0.1% |
| glove | 0.750 | 0.572 | n/a | n/a |

Near-copy share is n/a for GloVe: averaged vectors of any two job posts are already > 0.8 similar, so the cut-off says nothing there.

## Example: val fake post "Call Center Representative"

| similarity | family | title |
|---|---|---|
| 1.000 | 7 | Call Center Representative |
| 0.287 | 7 | Customer Service Administrator |
| 0.254 | 1 | Administrative Assistant/Receptionist |
| 0.211 | 1 | Office Assistant III |
| 0.155 | 7 | CUSTOMER SERVICE AGENT |
