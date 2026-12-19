"""Query-side and database-side expansion for global descriptors.

* αQE (Radenović et al., 2018): replace the query by a weighted mean of itself and its
  top-n results, weights (q.x_i)^α. It reduces to average query expansion at α = 0;
  the weighting makes it much less sensitive to n.
* DBA (database-side augmentation, Arandjelović & Zisserman 2012; Gordo et al. 2017):
  apply the same smoothing to every database vector, offline, using its own
  neighbours in the database.
Both assume the top results are mostly correct, so they help most when precision at
the top is already high and can hurt when it is not.
"""

from __future__ import annotations

import numpy as np

from ..features.whitening import l2n
from ..metrics import rank


def alpha_qe(queries: np.ndarray, database: np.ndarray, ranked: np.ndarray, n: int = 10, alpha: float = 3.0):
    """``ranked`` (Q, >=n) are the initial top results of each query in ``database``."""
    nn = database[ranked[:, :n]]  # (Q, n, D)
    w = np.clip(np.einsum("qd,qnd->qn", queries, nn), 0, None) ** alpha
    return l2n(queries + np.einsum("qn,qnd->qd", w, nn))


def dba(database: np.ndarray, k: int = 10, alpha: float = 3.0) -> np.ndarray:
    ranked = rank(database, database, k, exclude_self=True)
    return alpha_qe(database, database, ranked, k, alpha)
