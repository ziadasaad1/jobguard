"""
model_parts.py - small pieces that saved models depend on.

Kept in its own module so a saved model (joblib) can be loaded anywhere
(API, app, evaluation) as long as src/ is on sys.path.
"""
import scipy.sparse as sp


def select_cols(X, start, stop, dense=False):
    """Pick columns [start, stop) of the ALL matrix (order: F1, F2, F3, F4)."""
    Xs = X[:, start:stop]
    if dense and sp.issparse(Xs):
        Xs = Xs.toarray()
    return Xs
