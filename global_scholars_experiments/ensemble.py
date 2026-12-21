"""Validation-only calibration and ensemble fitting."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from .metrics import validate_probabilities


def fit_weights(probabilities, labels):
    blocks = [validate_probabilities(p, len(labels)) for p in probabilities]
    def objective(w):
        mix = np.average(np.stack(blocks), axis=0, weights=w)
        return -np.log(np.clip(mix[np.arange(len(labels)), labels], 1e-8, 1)).mean()
    n = len(blocks)
    fit = minimize(objective, np.full(n, 1/n), method="SLSQP",
                   bounds=[(0, 1)] * n, constraints=[{"type": "eq", "fun": lambda w: w.sum()-1}])
    if not fit.success: raise RuntimeError(f"Ensemble optimization failed: {fit.message}")
    return fit.x


def fit_temperature(probabilities, labels):
    p = validate_probabilities(probabilities, len(labels))
    logits = np.log(np.clip(p, 1e-8, 1))
    def objective(x):
        z = logits / np.exp(x[0]); z -= z.max(1, keepdims=True)
        return float((np.log(np.exp(z).sum(1)) - z[np.arange(len(labels)), labels]).mean())
    fit = minimize(objective, [0.0], bounds=[(-2, 2)])
    return float(np.exp(fit.x[0]))


def calibrate(prob, temperature):
    z = np.log(np.clip(prob, 1e-8, 1)) / temperature
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def fit_stacker(probabilities, labels):
    """Stack only out-of-fold or validation predictions; never test labels."""
    x = np.hstack([validate_probabilities(p, len(labels)) for p in probabilities])
    model = LogisticRegression(max_iter=1000, C=.1)
    model.fit(x, labels)
    return model


def predict_stacker(model, probabilities):
    p = model.predict_proba(np.hstack(probabilities))
    out = np.zeros((len(p), 4)); out[:, model.classes_] = p
    return out
