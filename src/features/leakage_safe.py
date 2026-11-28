"""
Features sem vazamento de dados (data leakage) para a base IBM AML HI-Small.

Vazamento é quando o modelo usa, no treino ou nas features, alguma informação
que não existiria no momento de decidir. Aqui a regra é: nada do período de
validação ou de teste entra nas features ou nos parâmetros do modelo.

As features caem em três tipos:

1. Por linha (valor, hora): usam só a própria transação.
2. Causais (janelas de 7 e 30 dias, últimas 3 transações): usam só transações
   anteriores da mesma conta, na ordem do tempo. Nunca olham para frente.
3. Contagens "aprendidas" (graus de rede, frequência de banco, estatísticas dos
   padrões de lavagem): são calculadas (fit) só com o treino e depois aplicadas
   (transform) à validação e ao teste. Conta que só aparece depois do treino
   recebe 0.

O pipeline antigo (notebook 02 apagado do repositório, versão em 2b67484^)
calculava o tipo 3 com a base inteira, inclusive o teste, e usava timestamp e
IDs de banco como features. O modo `leaky=True` de `build_features` reproduz
esse comportamento só para medir o efeito do vazamento; não use para treinar.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

RAW_COLUMNS = [
    "timestamp", "from_bank", "source", "to_bank", "target",
    "amount_received", "receiving_currency", "amount", "payment_currency",
    "payment_format", "is_fraud",
]

# Identificadores e tempo absoluto. Não generalizam para dados novos e, no caso
# do timestamp, deixam o modelo "saber" em que período está.
FORBIDDEN_FEATURES = frozenset({
    "timestamp", "from_bank", "to_bank", "source", "target",
    "Bank ID", "Bank ID_to", "Account Number", "Entity ID", "Entity Name",
    "Bank Name", "is_fraud",
})

PATTERN_TYPES = ["fan-out", "cycle", "gather-scatter", "stack", "unknown"]

ROW_FEATURES = ["amount", "amount_received", "hour"]
CAUSAL_FEATURES = [
    "source_amount_sum_7d", "source_amount_mean_7d", "source_amount_std_7d",
    "source_amount_sum_30d", "source_amount_mean_30d", "source_amount_std_30d",
    "rolling_amount_mean_3", "rolling_amount_std_3", "amount_cv_3",
]
COUNT_FEATURES = [
    "account_out_degree", "account_degree_centrality", "account_in_degree", "degree_ratio",
    "source_degree", "source_in_degree", "source_out_degree",
    "source_degree_centrality", "source_in_degree_centrality", "source_out_degree_centrality",
    "fan_out_degree", "fan_in_degree",
    "from_bank_frequency", "to_bank_frequency",
]
PATTERN_FEATURES = (
    [f"amount_zscore_{p}" for p in PATTERN_TYPES]
    + [f"amount_similarity_{p}" for p in PATTERN_TYPES]
    + ["amount_pattern_similarity_max", "amount_pattern_similarity_mean"]
)

# As 38 features do modelo sem vazamento: as 44 do modelo antigo
# (artifacts/feature_importance.csv) menos timestamp, 4 IDs de banco e uma
# constante (hour_pattern_similarity).
SAFE_FEATURES = ROW_FEATURES + CAUSAL_FEATURES + COUNT_FEATURES + PATTERN_FEATURES

# Colunas extras que o modelo antigo usava. Só para a reprodução do vazamento.
LEAKY_EXTRA_FEATURES = ["timestamp", "from_bank", "to_bank", "Bank ID", "Bank ID_to",
                        "hour_pattern_similarity"]


def assert_no_forbidden(features: List[str]) -> None:
    """Falha se alguma feature for ID ou timestamp."""
    bad = sorted(set(features) & FORBIDDEN_FEATURES)
    if bad:
        raise ValueError(f"Features proibidas (ID ou tempo absoluto): {bad}")


# ---------------------------------------------------------------------------
# Carga e divisão temporal
# ---------------------------------------------------------------------------

def load_transactions(path: str | Path) -> pd.DataFrame:
    """
    Lê HI-Small_Trans.csv, aplica a mesma limpeza do pipeline antigo
    (remove duplicatas e valores <= 0) e ordena pelo tempo.

    As contas viram inteiros (`source_id`, `target_id`) para economizar memória.
    """
    df = pd.read_csv(path, dtype={1: "int32", 3: "int32", 10: "int8"})
    df.columns = RAW_COLUMNS
    df = df.drop_duplicates()
    df = df.dropna(subset=["amount", "timestamp"])
    df = df[df["amount"] > 0]
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y/%m/%d %H:%M")
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    return add_account_ids(df)


def add_account_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Troca os textos das contas por inteiros (mesmo código em origem e destino)."""
    n = len(df)
    codes, _ = pd.factorize(pd.concat([df["source"], df["target"]], ignore_index=True))
    df = df.copy()
    df["source_id"] = codes[:n].astype(np.int32)
    df["target_id"] = codes[n:].astype(np.int32)
    return df


def temporal_split(n_rows: int, val_frac: float = 0.10, test_frac: float = 0.20) -> Dict[str, slice]:
    """
    Divide linhas já ordenadas pelo tempo em treino, validação e teste.

    O teste são os últimos `test_frac` (mesmo corte do modelo antigo, 80/20).
    A validação são os `val_frac` imediatamente anteriores ao teste. Ela serve
    para parada antecipada, calibração e escolha do limiar; o teste não é
    usado para nenhuma escolha.
    """
    test_start = int(n_rows * (1 - test_frac))
    val_start = int(n_rows * (1 - test_frac - val_frac))
    if not 0 < val_start <= test_start < n_rows:
        raise ValueError("Frações de validação/teste inválidas")
    return {
        "train": slice(0, val_start),
        "val": slice(val_start, test_start),
        "test": slice(test_start, n_rows),
    }


# ---------------------------------------------------------------------------
# Tipo 2: features causais (só passado da mesma conta)
# ---------------------------------------------------------------------------

def add_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Janelas por conta de origem que só olham para trás.

    - source_amount_{sum,mean,std}_{7,30}d: transações da conta nos últimos 7/30
      dias, incluindo a atual (janela (t - w, t], como `rolling('7D')` do pandas).
    - rolling_amount_{mean,std}_3 e amount_cv_3: últimas 3 transações da conta.

    Transações com o mesmo minuto entram na ordem do arquivo; a janela termina
    na linha atual, então uma transação nunca vê as que vêm depois dela.
    """
    out = df.copy()
    # Ordena por conta e, dentro da conta, pela posição no tempo (df já vem
    # ordenado pelo tempo). O groupby devolve os grupos nessa mesma ordem,
    # então os resultados voltam para as linhas originais por posição.
    order = np.lexsort((np.arange(len(df)), df["source_id"].to_numpy()))
    s = df.iloc[order][["source_id", "timestamp", "amount"]].reset_index(drop=True)
    g = s.groupby("source_id", sort=True)

    def back(values) -> np.ndarray:
        arr = np.empty(len(df), dtype=np.float64)
        arr[order] = np.asarray(values, dtype=np.float64)
        return arr

    for w in (7, 30):
        r = g.rolling(f"{w}D", on="timestamp", min_periods=1)["amount"]
        for stat in ("sum", "mean", "std"):
            out[f"source_amount_{stat}_{w}d"] = np.nan_to_num(back(getattr(r, stat)()), nan=0.0)

    r3 = g["amount"].rolling(3)
    out["rolling_amount_mean_3"] = back(r3.mean())
    out["rolling_amount_std_3"] = back(r3.std())
    out["amount_cv_3"] = out["rolling_amount_std_3"] / (out["rolling_amount_mean_3"] + 1e-6)
    out["hour"] = df["timestamp"].dt.hour.astype(np.int16)
    return out


# ---------------------------------------------------------------------------
# Tipo 3: contagens aprendidas só com o treino
# ---------------------------------------------------------------------------

class TrainOnlyGraphCounts:
    """
    Graus de rede e frequência de banco, com as mesmas definições do pipeline
    antigo, mas "aprendidos" num recorte (o treino) e aplicados a qualquer linha.

    - account_out_degree / account_degree_centrality: nº de transações enviadas
      pela conta de origem (o código antigo calculava as duas iguais).
    - account_in_degree: nº de transações recebidas pela conta de destino.
    - source_out_degree = fan_out_degree: nº de destinos distintos da origem.
    - source_in_degree: nº de remetentes distintos da origem.
    - source_degree: soma dos dois; *_centrality: dividido por (nós - 1).
    - fan_in_degree: nº de remetentes distintos do destino.
    - from/to_bank_frequency: fatia das transações do treino feitas pelo banco.
    """

    def fit(self, fit_df: pd.DataFrame) -> "TrainOnlyGraphCounts":
        n_ids = int(max(fit_df["source_id"].max(), fit_df["target_id"].max())) + 1
        src = fit_df["source_id"].to_numpy()
        dst = fit_df["target_id"].to_numpy()

        self.out_tx = np.bincount(src, minlength=n_ids)
        self.in_tx = np.bincount(dst, minlength=n_ids)

        pairs = np.unique(src.astype(np.int64) * n_ids + dst)
        self.out_unique = np.bincount(pairs // n_ids, minlength=n_ids)
        self.in_unique = np.bincount(pairs % n_ids, minlength=n_ids)

        self.n_nodes = int(np.union1d(np.unique(src), np.unique(dst)).size)
        self.from_bank_freq = fit_df["from_bank"].value_counts(normalize=True)
        self.to_bank_freq = fit_df["to_bank"].value_counts(normalize=True)
        return self

    @staticmethod
    def _lookup(table: np.ndarray, ids: np.ndarray) -> np.ndarray:
        result = np.zeros(len(ids), dtype=np.float64)
        known = ids < len(table)
        result[known] = table[ids[known]]
        return result

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        src = df["source_id"].to_numpy()
        dst = df["target_id"].to_numpy()
        denom = max(self.n_nodes - 1, 1)

        out["account_out_degree"] = self._lookup(self.out_tx, src)
        out["account_degree_centrality"] = out["account_out_degree"]
        out["account_in_degree"] = self._lookup(self.in_tx, dst)
        out["degree_ratio"] = out["account_out_degree"] / (out["account_in_degree"] + 1)

        out["source_out_degree"] = self._lookup(self.out_unique, src)
        out["source_in_degree"] = self._lookup(self.in_unique, src)
        out["source_degree"] = out["source_out_degree"] + out["source_in_degree"]
        out["source_degree_centrality"] = out["source_degree"] / denom
        out["source_in_degree_centrality"] = out["source_in_degree"] / denom
        out["source_out_degree_centrality"] = out["source_out_degree"] / denom

        out["fan_out_degree"] = out["source_out_degree"]
        out["fan_in_degree"] = self._lookup(self.in_unique, dst)

        out["from_bank_frequency"] = df["from_bank"].map(self.from_bank_freq).fillna(0).to_numpy()
        out["to_bank_frequency"] = df["to_bank"].map(self.to_bank_freq).fillna(0).to_numpy()
        return out


def load_patterns(path: str | Path) -> pd.DataFrame:
    """
    Lê HI-Small_Patterns.txt (a lista das transações de lavagem, isto é, rótulos).
    Mesmo parse de src/features/pattern_engineering.py: o campo 5 vira `amount`.
    """
    rows = []
    text = Path(path).read_text()
    for block in text.strip().split("BEGIN LAUNDERING ATTEMPT")[1:]:
        lines = block.strip().split("\n")
        header = lines[0]
        if "FAN-OUT" in header:
            ptype = "fan-out"
        elif "CYCLE" in header:
            ptype = "cycle"
        elif "GATHER-SCATTER" in header:
            ptype = "gather-scatter"
        elif "STACK" in header:
            ptype = "stack"
        else:
            ptype = "unknown"
        for line in lines[1:]:
            if line.startswith("END LAUNDERING ATTEMPT") or not line.strip():
                continue
            parts = line.split(",")
            if len(parts) >= 11:
                rows.append((parts[0], float(parts[5]), ptype))
    patterns = pd.DataFrame(rows, columns=["timestamp", "amount", "pattern_type"])
    patterns["timestamp"] = pd.to_datetime(patterns["timestamp"], format="%Y/%m/%d %H:%M")
    return patterns


class PatternAmountFeatures:
    """
    Distância do valor da transação até o valor médio de cada tipo de padrão de
    lavagem. A média e o desvio vêm dos rótulos, então só podem usar padrões
    que aconteceram até o fim do treino (`cutoff`).
    """

    def fit(self, patterns: pd.DataFrame, cutoff: Optional[pd.Timestamp]) -> "PatternAmountFeatures":
        if cutoff is not None:
            patterns = patterns[patterns["timestamp"] <= cutoff]
        stats = patterns.groupby("pattern_type")["amount"].agg(["mean", "std"]).round(2)
        self.stats = {p: (stats.loc[p, "mean"], stats.loc[p, "std"]) for p in stats.index}
        self.n_patterns_used = int(len(patterns))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        amount = df["amount"].to_numpy()
        for p in PATTERN_TYPES:
            if p not in self.stats or not self.stats[p][1] > 0:
                out[f"amount_zscore_{p}"] = np.nan
                out[f"amount_similarity_{p}"] = np.nan
                continue
            mean, std = self.stats[p]
            z = (amount - mean) / std
            out[f"amount_zscore_{p}"] = z
            out[f"amount_similarity_{p}"] = np.exp(-0.5 * z ** 2)
        sims = out[[f"amount_similarity_{p}" for p in PATTERN_TYPES]]
        out["amount_pattern_similarity_max"] = sims.max(axis=1)
        out["amount_pattern_similarity_mean"] = sims.mean(axis=1)
        return out


# ---------------------------------------------------------------------------
# Montagem
# ---------------------------------------------------------------------------

def build_features(
    df: pd.DataFrame,
    fit_slice: slice,
    patterns: pd.DataFrame,
    leaky: bool = False,
    causal: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Monta a matriz de features para todas as linhas de `df` (ordenado pelo tempo).

    Modo seguro (padrão): contagens e estatísticas de padrões aprendidas só nas
    linhas de `fit_slice` (o treino); sem IDs nem timestamp. Retorna SAFE_FEATURES.

    Modo `leaky=True`: reproduz o pipeline antigo (contagens e padrões com a
    base inteira, timestamp e IDs de banco como features). Só para medir o
    efeito do vazamento.

    `causal` aceita o resultado de `add_causal_features(df)` já calculado (ele
    não depende do recorte de treino), para não repetir a conta.
    """
    fit_df = df if leaky else df.iloc[fit_slice]
    cutoff = None if leaky else fit_df["timestamp"].max()

    base = add_causal_features(df) if causal is None else causal
    counts = TrainOnlyGraphCounts().fit(fit_df).transform(df)
    pattern_model = PatternAmountFeatures().fit(patterns, cutoff)
    pattern_feats = pattern_model.transform(df)

    X = pd.concat([base[ROW_FEATURES + CAUSAL_FEATURES], counts, pattern_feats], axis=1)
    columns = list(SAFE_FEATURES)

    if leaky:
        X["timestamp"] = df["timestamp"].astype("int64") // 10**9
        X["from_bank"] = df["from_bank"].to_numpy()
        X["to_bank"] = df["to_bank"].to_numpy()
        # No pipeline antigo, "Bank ID" e "Bank ID_to" vinham do cadastro de contas
        # e repetem o banco de origem e de destino.
        X["Bank ID"] = df["from_bank"].to_numpy()
        X["Bank ID_to"] = df["to_bank"].to_numpy()
        X["hour_pattern_similarity"] = _hour_pattern_similarity(df, patterns)
        columns += LEAKY_EXTRA_FEATURES
    else:
        assert_no_forbidden(columns)

    # O notebook 03 preenchia vazios com 0 antes de treinar.
    return X[columns].fillna(0).astype(np.float32)


def _hour_pattern_similarity(df: pd.DataFrame, patterns: pd.DataFrame) -> float:
    """Constante do pipeline antigo (mesmo valor em todas as linhas)."""
    p = patterns["timestamp"].dt.hour.value_counts(normalize=True)
    t = df["timestamp"].dt.hour.value_counts(normalize=True)
    return float(sum(min(p.get(h, 0), t.get(h, 0)) for h in set(p.index) & set(t.index)))
