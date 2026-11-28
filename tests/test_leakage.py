"""
Testes de vazamento de dados (data leakage) das features do modelo.

Cada teste monta uma base pequena em que o treino e o teste são conhecidos e
confere que nada do período de teste muda as features. Se alguém voltar a
calcular as contagens com a base inteira (como o pipeline antigo fazia), estes
testes reprovam.
"""
import numpy as np
import pandas as pd
import pytest

from src.features.leakage_safe import (
    CAUSAL_FEATURES, COUNT_FEATURES, FORBIDDEN_FEATURES, PATTERN_FEATURES, PATTERN_TYPES,
    SAFE_FEATURES, add_account_ids, build_features, temporal_split,
)

T0 = pd.Timestamp("2022-09-01")

# Treino: linhas 0-5. Teste: linhas 6-11.
# A conta A manda para 2 contas no treino e para 4 contas novas no teste.
TRAIN_ROWS = [
    (0, "A", "B", 100.0), (10, "A", "C", 200.0), (20, "A", "B", 300.0),
    (30, "X", "B", 50.0), (40, "Y", "C", 60.0), (50, "X", "C", 70.0),
]
TEST_ROWS = [
    (60, "A", "D", 400.0), (70, "A", "E", 500.0), (80, "A", "F", 600.0),
    (90, "A", "G", 700.0), (100, "Z", "B", 80.0), (110, "W", "B", 90.0),
]
FIT = slice(0, len(TRAIN_ROWS))
TEST = slice(len(TRAIN_ROWS), len(TRAIN_ROWS) + len(TEST_ROWS))


def make_df(rows):
    df = pd.DataFrame(rows, columns=["minute", "source", "target", "amount"])
    df["timestamp"] = T0 + pd.to_timedelta(df["minute"], unit="m")
    df["amount_received"] = df["amount"]
    df["from_bank"] = np.where(df["source"].isin(["A", "X"]), 1, 2)
    df["to_bank"] = 3
    df["is_fraud"] = 0
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    return add_account_ids(df)


@pytest.fixture
def patterns():
    """Padrões de lavagem: metade antes do fim do treino, metade depois."""
    rows = []
    for i, p in enumerate(PATTERN_TYPES):
        rows += [(T0 + pd.Timedelta(minutes=1), 100.0 + i, p), (T0 + pd.Timedelta(minutes=2), 300.0 + i, p)]
        rows += [(T0 + pd.Timedelta(minutes=90), 9_000.0 + i, p), (T0 + pd.Timedelta(minutes=95), 50_000.0, p)]
    return pd.DataFrame(rows, columns=["timestamp", "amount", "pattern_type"])


def test_fan_out_degree_counts_only_training_rows(patterns):
    """A conta A tem 2 destinos no treino. No teste ela continua valendo 2, não 6."""
    df = make_df(TRAIN_ROWS + TEST_ROWS)
    X = build_features(df, FIT, patterns)
    a_test = (df["source"] == "A").to_numpy() & (np.arange(len(df)) >= TEST.start)

    assert (X.loc[a_test, "fan_out_degree"] == 2).all()
    assert (X.loc[a_test, "source_out_degree"] == 2).all()
    assert (X.loc[a_test, "account_out_degree"] == 3).all()   # 3 transações de A no treino


def test_fan_in_degree_counts_only_training_rows(patterns):
    """B recebe de A e X no treino. Os remetentes novos do teste (Z, W) não contam."""
    df = make_df(TRAIN_ROWS + TEST_ROWS)
    X = build_features(df, FIT, patterns)
    b_test = (df["target"] == "B").to_numpy() & (np.arange(len(df)) >= TEST.start)

    assert (X.loc[b_test, "fan_in_degree"] == 2).all()
    assert (X.loc[b_test, "account_in_degree"] == 3).all()


def test_account_seen_only_in_test_gets_zero(patterns):
    df = make_df(TRAIN_ROWS + TEST_ROWS)
    X = build_features(df, FIT, patterns)
    z = (df["source"] == "Z").to_numpy()

    assert (X.loc[z, ["fan_out_degree", "account_out_degree", "source_degree"]] == 0).all().all()
    assert (X.loc[z, "from_bank_frequency"] == (df["from_bank"].iloc[FIT] == 2).mean()).all()


def test_adding_test_period_rows_does_not_change_any_count(patterns):
    """Acrescentar transações no período de teste não pode mexer em nenhuma contagem."""
    base = make_df(TRAIN_ROWS + TEST_ROWS)
    extra = [(115, "A", f"NOVA{i}", 1.0) for i in range(5)] + [(116, "X", "B", 1.0)]
    bigger = make_df(TRAIN_ROWS + TEST_ROWS + extra)   # as linhas extras vêm por último

    X1 = build_features(base, FIT, patterns)
    X2 = build_features(bigger, FIT, patterns).iloc[:len(base)]

    pd.testing.assert_frame_equal(X1[COUNT_FEATURES], X2[COUNT_FEATURES])
    pd.testing.assert_frame_equal(X1[PATTERN_FEATURES], X2[PATTERN_FEATURES])


def test_pattern_stats_use_only_patterns_until_end_of_training(patterns):
    """Os rótulos dos padrões depois do treino não podem mexer nos z-scores."""
    df = make_df(TRAIN_ROWS + TEST_ROWS)
    X1 = build_features(df, FIT, patterns)

    later = patterns["timestamp"] > df["timestamp"].iloc[FIT].max()
    altered = patterns.copy()
    altered.loc[later, "amount"] = altered.loc[later, "amount"] * 1000
    X2 = build_features(df, FIT, altered)

    pd.testing.assert_frame_equal(X1[PATTERN_FEATURES], X2[PATTERN_FEATURES])
    # z-score de A no treino com a média e o desvio dos dois padrões anteriores
    mean, std = round(np.mean([100.0, 300.0]), 2), round(np.std([100.0, 300.0], ddof=1), 2)
    assert X1.loc[0, "amount_zscore_fan-out"] == pytest.approx((100.0 - mean) / std, rel=1e-5)


def test_causal_features_never_look_ahead(patterns):
    """Mudar uma transação futura não muda as janelas das transações anteriores."""
    df = make_df(TRAIN_ROWS + TEST_ROWS)
    future = make_df(TRAIN_ROWS + [(m, s, t, v * 100) for m, s, t, v in TEST_ROWS])

    X1 = build_features(df, FIT, patterns)
    X2 = build_features(future, FIT, patterns)

    pd.testing.assert_frame_equal(X1[CAUSAL_FEATURES].iloc[FIT], X2[CAUSAL_FEATURES].iloc[FIT])
    # Janela de 7 dias da 3ª transação de A: 100 + 200 + 300
    assert X1.loc[2, "source_amount_sum_7d"] == pytest.approx(600.0)


def test_safe_features_exclude_ids_and_timestamp(patterns):
    df = make_df(TRAIN_ROWS + TEST_ROWS)
    X = build_features(df, FIT, patterns)

    assert list(X.columns) == SAFE_FEATURES
    assert not set(X.columns) & FORBIDDEN_FEATURES


def test_leaky_mode_reproduces_old_pipeline(patterns):
    """O modo antigo conta o teste (6 destinos de A) e põe timestamp e IDs. Por isso não é usado."""
    df = make_df(TRAIN_ROWS + TEST_ROWS)
    X = build_features(df, FIT, patterns, leaky=True)
    a = (df["source"] == "A").to_numpy()

    assert (X.loc[a, "fan_out_degree"] == 6).all()
    assert {"timestamp", "from_bank", "Bank ID"} <= set(X.columns)


def test_temporal_split_keeps_time_order():
    splits = temporal_split(1000)

    assert splits["train"] == slice(0, 700)
    assert splits["val"] == slice(700, 800)
    assert splits["test"] == slice(800, 1000)   # mesmo corte 80/20 do modelo antigo
