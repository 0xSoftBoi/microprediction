"""
CrunchDAO — Structural Break "Real-Time Edition" ($100k, streaming) starter.

Unlike the Open Benchmark (batch: whole before/after series at once), the 2026
Real-Time edition reveals observations ONE AT A TIME after a historical reference
segment, and you emit a cumulative "a break has occurred" score after each point,
with no look-ahead. That is an online change-point problem, which fits Peter
Cotton's `midone` `Attacker` interface.

This file provides a `BreakAttacker` that:
  * builds a reference distribution from the pre-break history,
  * for each new streamed point, updates an online CUSUM plus a parametric
    Gaussian tail-surprise heuristic against that reference,
  * returns a monotone, ever-growing break score (good for ROC-AUC ranking).

It subclasses midone's `Attacker` when installed (so it drops straight into the
midone/CrunchDAO streaming runner), and falls back to a self-contained base class
so the file is runnable and testable on its own.

Install for real use:  pip install midone
"""

from __future__ import annotations

import numpy as np

try:
    from midone import Attacker as _MidoneAttacker  # streaming runner base
    HAVE_MIDONE = True
except Exception:  # self-contained fallback so this file runs anywhere
    HAVE_MIDONE = False

    class _MidoneAttacker:  # minimal stand-in mirroring the midone surface
        def __init__(self, *args, **kwargs):
            self.history: list[float] = []

        def tick(self, x: float) -> None:  # override point for assimilation
            pass

        def predict(self, horizon: int = 1) -> float:
            return 0.0

        def tick_and_predict(self, x: float, horizon: int = 1) -> float:
            self.tick(x)
            return self.predict(horizon)


class BreakAttacker(_MidoneAttacker):
    """Online structural-break detector with a monotone break score.

    Two complementary online signals, combined:
      * Standardized CUSUM of deviations from the reference mean (level shifts).
      * A two-sided CUSUM on z²−1 (variance shifts under a standardized,
        unit-variance reference). This is a ranking heuristic, not a calibrated
        test or false-alarm guarantee.
    """

    def __init__(self, warmup: int = 50, cusum_k: float = 0.5, variance_k: float = 0.5):
        super().__init__()
        if warmup < 2:
            raise ValueError("warmup must be at least 2")
        if not np.isfinite(cusum_k) or cusum_k < 0:
            raise ValueError("cusum_k must be finite and non-negative")
        if not np.isfinite(variance_k) or variance_k < 0:
            raise ValueError("variance_k must be finite and non-negative")
        self.warmup = warmup
        self.cusum_k = cusum_k          # level-shift slack in standard deviations
        self.variance_k = variance_k    # variance-shift slack in z² units
        self._ref: list[float] = []
        self._mu = 0.0
        self._sigma = 1.0
        self._ready = False
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0
        self._variance_cusum_pos = 0.0
        self._variance_cusum_neg = 0.0
        self._score = 0.0

    def _finalize_reference(self) -> None:
        arr = np.asarray(self._ref, dtype=float)
        self._mu = float(arr.mean())
        self._sigma = float(arr.std(ddof=1)) or 1.0
        self._ready = True

    def tick(self, x: float) -> None:
        """Assimilate one streamed observation and update the break score."""
        if not np.isfinite(x):
            return

        if not self._ready:
            self._ref.append(float(x))
            if len(self._ref) >= self.warmup:
                self._finalize_reference()
            return

        z = (x - self._mu) / self._sigma

        # Two-sided CUSUM with slack k (Page's scheme), standardized.
        self._cusum_pos = max(0.0, self._cusum_pos + z - self.cusum_k)
        self._cusum_neg = max(0.0, self._cusum_neg - z - self.cusum_k)
        cusum = max(self._cusum_pos, self._cusum_neg)

        # A standardized reference has E[z²] ~= 1. A two-sided CUSUM on
        # z² - 1 reacts to sustained variance increases or decreases without
        # pretending that fitted Gaussian tail areas are conformal p-values.
        variance_residual = z * z - 1.0
        self._variance_cusum_pos = max(
            0.0, self._variance_cusum_pos + variance_residual - self.variance_k
        )
        self._variance_cusum_neg = max(
            0.0, self._variance_cusum_neg - variance_residual - self.variance_k
        )
        variance_cusum = max(self._variance_cusum_pos, self._variance_cusum_neg)

        # Monotone ranking score, not a calibrated probability.
        self._score = max(self._score, cusum + variance_cusum)

    def predict(self, horizon: int = 1) -> float:
        """Return the current cumulative break score (>= 0, non-decreasing)."""
        return float(self._score)

    # Convenience for the batch/local case: score a full stream.
    def score_stream(self, values) -> float:
        for x in values:
            self.tick_and_predict(x) if HAVE_MIDONE else (self.tick(x), self.predict())
        return self.predict()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    from sklearn.metrics import roc_auc_score

    def stream(break_it):
        ref = rng.normal(0, 1, 200)
        tail = rng.normal(1.5, 2.0, 200) if break_it else rng.normal(0, 1, 200)
        return np.concatenate([ref, tail])

    labels = [i % 2 == 0 for i in range(120)]
    scores = []
    for lab in labels:
        att = BreakAttacker(warmup=150)
        scores.append(att.score_stream(stream(lab)))

    print(f"midone available: {HAVE_MIDONE}")
    print(f"streaming detector ROC AUC on synthetic data: "
          f"{roc_auc_score(labels, scores):.3f}")
