"""
Explica a diferença entre a PR-AUC da validação cruzada do Optuna (0,196 no
melhor trial do XGBoost, notebook 03) e a do teste (0,389).

Refaz a mesma validação cruzada do notebook 03 (TimeSeriesSplit com 5 dobras
nos 80% mais antigos, parada antecipada de 20 rodadas na própria dobra,
scale_pos_weight do treino inteiro) com as features antigas (com vazamento)
e os hiperparâmetros do modelo antigo, e guarda o resultado de cada dobra.

Uso (depois de scripts/train_leakfree.py, que deixa as features em cache):
    python scripts/explain_cv_gap.py
Saída: artifacts/leakfree/cv_gap.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from train_leakfree import OLD_N_TREES, OLD_PARAMS, PATTERNS, RAW, get_features  # noqa: E402
from src.features.leakage_safe import load_patterns, load_transactions, temporal_split  # noqa: E402


def main() -> int:
    df = load_transactions(RAW)
    df = df.drop(columns=["source", "target", "receiving_currency", "payment_currency", "payment_format"])
    y = df["is_fraud"].to_numpy().astype(np.int32)
    ts = df["timestamp"]
    splits = temporal_split(len(df))
    X = get_features(df, splits, load_patterns(PATTERNS), leaky=True, fit_slice=slice(0, len(df)))

    n = splits["test"].start  # os 80% mais antigos, como no notebook 03
    X_train = np.ascontiguousarray(X.iloc[:n].to_numpy(), dtype=np.float32)
    y_train = y[:n]
    del X
    params = dict(OLD_PARAMS, scale_pos_weight=float((y_train == 0).sum() / (y_train == 1).sum()))

    folds = []
    for k, (tr, va) in enumerate(TimeSeriesSplit(n_splits=5).split(X_train)):
        t = time.time()
        dtr = xgb.QuantileDMatrix(X_train[tr], label=y_train[tr])
        dva = xgb.QuantileDMatrix(X_train[va], label=y_train[va], ref=dtr)
        booster = xgb.train(params, dtr, num_boost_round=OLD_N_TREES, evals=[(dva, "val")],
                            early_stopping_rounds=20, verbose_eval=False)
        n_trees = booster.best_iteration + 1
        score = booster.inplace_predict(X_train[va], iteration_range=(0, n_trees))
        fold = {
            "fold": k,
            "train_rows": int(len(tr)),
            "train_positives": int(y_train[tr].sum()),
            "val_first_timestamp": str(ts.iloc[va[0]]),
            "val_last_timestamp": str(ts.iloc[va[-1]]),
            "val_positive_rate": float(y_train[va].mean()),
            "n_trees_after_early_stopping": int(n_trees),
            "val_pr_auc": float(average_precision_score(y_train[va], score)),
        }
        folds.append(fold)
        print(json.dumps(fold), f"({time.time() - t:.0f}s)", flush=True)
        del dtr, dva, booster

    out = {
        "description": "CV do notebook 03 refeita com as features antigas (com vazamento) e os "
                       "hiperparâmetros do modelo antigo.",
        "optuna_best_cv_pr_auc_xgboost_notebook03": 0.1960,
        "folds": folds,
        "mean_val_pr_auc": float(np.mean([f["val_pr_auc"] for f in folds])),
    }
    path = ROOT / "artifacts" / "leakfree" / "cv_gap.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] {path} média={out['mean_val_pr_auc']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
