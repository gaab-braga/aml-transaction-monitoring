"""
Drift medido contra a distribuição do treino (PSI).

Antes, calculate_drift_score olhava só o lote atual (|média| / desvio), então um
lote idêntico ao treino podia dar "drift" alto, e um lote deslocado podia passar.
"""
import numpy as np
import pandas as pd

from src.monitoring.service import AMLMonitor


def batch(mean, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"amount": rng.normal(mean, 1, n), "count": rng.poisson(5, n)})


def test_same_distribution_as_training_has_low_drift():
    """Treino centrado em 5: um lote igual ao treino precisa dar drift perto de 0."""
    monitor = AMLMonitor(reference=batch(5, seed=1))

    assert monitor.calculate_drift_score(batch(5, seed=2)) < 0.1


def test_shifted_distribution_has_high_drift():
    monitor = AMLMonitor(reference=batch(0, seed=1))
    shifted = batch(0, seed=2)
    shifted["amount"] += 2

    assert monitor.calculate_drift_score(shifted) > 0.25


def test_reference_can_be_set_after_creation():
    monitor = AMLMonitor()
    monitor.set_reference(batch(0, seed=1))

    assert set(monitor.reference) == {"amount", "count"}
    assert monitor.calculate_drift_score(batch(0, seed=2)) < 0.1
