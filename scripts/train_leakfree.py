"""
Treina e avalia o XGBoost sem vazamento de dados e mede o efeito do vazamento.

Uso:
    git lfs pull --include="data/raw/HI-Small_Trans.csv"
    python scripts/train_leakfree.py                    # todas as variantes
    python scripts/train_leakfree.py --variants safe    # só o modelo principal

Divisão temporal (linhas ordenadas pelo tempo):
    treino     = 70% mais antigos
    validação  = 10% seguintes (parada antecipada, calibração, limiar)
    teste      = 20% mais recentes (o mesmo corte do modelo antigo)

Variantes (todas avaliadas no mesmo teste):
    old_repro   features com vazamento, treino 80%, 760 árvores (protocolo antigo)
    safe_80     features sem vazamento, treino 80%, 760 árvores (só muda a feature)
    leaky_70    features com vazamento, protocolo novo (70/10/20)
    safe        features sem vazamento, protocolo novo (modelo principal)

Saídas do modelo principal em artifacts/leakfree/:
    test_predictions.csv.gz   score, score_calibrated, label, after_sep10
    metrics.json              métricas, divisão, limiar, variantes
    shap_importance.json      SHAP (TreeSHAP do próprio XGBoost) no teste
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.leakage_safe import (  # noqa: E402
    CAUSAL_FEATURES, LEAKY_EXTRA_FEATURES, ROW_FEATURES, SAFE_FEATURES, add_causal_features,
    build_features, load_patterns, load_transactions, temporal_split,
)

RAW = ROOT / "data" / "raw" / "HI-Small_Trans.csv"
PATTERNS = ROOT / "data" / "raw" / "HI-Small_Patterns.txt"
CACHE = ROOT / "data" / "processed"          # ignorado pelo git
OUT = ROOT / "artifacts" / "leakfree"
MODEL_OUT = ROOT / "models" / "leakfree_xgb.pkl"   # *.pkl é ignorado pelo git

# Custos do notebook 04: investigar um alerta falso custa 50; perder uma lavagem, 5.000.
COST_FP, COST_FN = 50, 5000
TAIL_START = pd.Timestamp("2022-09-11")
SEED = 42

# Hiperparâmetros do modelo antigo (artifacts/model_card.json). Mantidos para que a
# comparação mude só as features e o protocolo.
OLD_PARAMS = {
    "learning_rate": 0.09953644061600488,
    "max_depth": 12,
    "subsample": 0.8374513696099152,
    "colsample_bytree": 0.9487908803055531,
    "reg_alpha": 0.11098793316786999,
    "reg_lambda": 4.9478218218206615,
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "seed": SEED,
    "nthread": -1,
}
OLD_N_TREES = 760
EARLY_STOPPING = 50

VARIANTS = {
    "old_repro": {"leaky": True, "train": "train+val", "early_stopping": False},
    "safe_80": {"leaky": False, "train": "train+val", "early_stopping": False},
    "leaky_70": {"leaky": True, "train": "train", "early_stopping": True},
    "safe": {"leaky": False, "train": "train", "early_stopping": True},
}


def ranking_metrics(y: np.ndarray, score: np.ndarray) -> dict:
    """Mesmas fórmulas de scripts/recompute_metrics.py."""
    top = y[np.argsort(-score, kind="stable")]
    fpr, tpr, _ = roc_curve(y, score)
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "positive_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "precision@100": float(top[:100].mean()),
        "precision@500": float(top[:500].mean()),
        "precision@1000": float(top[:1000].mean()),
        "recall_at_5pct_fpr": float(tpr[fpr <= 0.05].max()),
    }


def cost_threshold(y: np.ndarray, prob: np.ndarray) -> dict:
    """Limiar que minimiza 50 x falsos positivos + 5.000 x falsos negativos."""
    order = np.argsort(-prob, kind="stable")
    p, yy = prob[order], y[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    # Só faz sentido cortar onde o score muda (empates ficam do mesmo lado).
    last_of_value = np.r_[p[1:] != p[:-1], True]
    cost = COST_FP * fp + COST_FN * (yy.sum() - tp)
    cost = np.where(last_of_value, cost, np.inf)
    i = int(np.argmin(cost))
    return {"threshold": float(p[i]), "expected_cost_on_fit_set": float(cost[i])}


def at_threshold(y: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    alert = prob >= threshold
    tp = int((alert & (y == 1)).sum())
    fp = int((alert & (y == 0)).sum())
    fn = int((~alert & (y == 1)).sum())
    return {
        "threshold": float(threshold),
        "alerts": int(alert.sum()),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "cost": float(COST_FP * fp + COST_FN * fn),
    }


def get_causal(df: pd.DataFrame) -> pd.DataFrame:
    """Features causais (iguais em todas as variantes), com cache local."""
    path = CACHE / f"leakfree_causal_{len(df)}.parquet"
    if path.exists():
        print(f"[features] lendo cache {path.name}")
        return pd.read_parquet(path)
    t = time.time()
    causal = add_causal_features(df)[ROW_FEATURES + CAUSAL_FEATURES]
    print(f"[features] causais em {time.time() - t:.0f}s")
    CACHE.mkdir(parents=True, exist_ok=True)
    causal.to_parquet(path)
    return causal


def get_features(df: pd.DataFrame, splits: dict, patterns: pd.DataFrame, leaky: bool,
                 fit_slice: slice) -> pd.DataFrame:
    """Calcula (ou lê do cache local) a matriz de features."""
    tag = ("leaky" if leaky else f"safe_fit{fit_slice.stop}") + f"_{len(df)}"
    path = CACHE / f"leakfree_features_{tag}.parquet"
    if path.exists():
        print(f"[features] lendo cache {path.name}")
        return pd.read_parquet(path)
    t = time.time()
    X = build_features(df, fit_slice, patterns, leaky=leaky, causal=get_causal(df))
    print(f"[features] {tag}: {X.shape} em {time.time() - t:.0f}s")
    CACHE.mkdir(parents=True, exist_ok=True)
    X.to_parquet(path)
    return X


def train_variant(name: str, X: pd.DataFrame, y: np.ndarray, splits: dict) -> dict:
    cfg = VARIANTS[name]
    tr = slice(0, splits["val"].stop) if cfg["train"] == "train+val" else splits["train"]
    y_tr = y[tr]
    params = dict(OLD_PARAMS, scale_pos_weight=float((y_tr == 0).sum() / (y_tr == 1).sum()))

    t = time.time()
    dtrain = xgb.QuantileDMatrix(X.iloc[tr].to_numpy(), label=y_tr, feature_names=list(X.columns))
    evals, kwargs = [], {}
    if cfg["early_stopping"]:
        dval = xgb.QuantileDMatrix(X.iloc[splits["val"]].to_numpy(), label=y[splits["val"]],
                                   ref=dtrain, feature_names=list(X.columns))
        evals = [(dval, "val")]
        kwargs = {"early_stopping_rounds": EARLY_STOPPING}
    booster = xgb.train(params, dtrain, num_boost_round=OLD_N_TREES, evals=evals,
                        verbose_eval=100 if evals else False, **kwargs)
    del dtrain
    n_trees = booster.best_iteration + 1 if cfg["early_stopping"] else OLD_N_TREES
    print(f"[{name}] treino em {time.time() - t:.0f}s, {n_trees} árvores")

    def score(part: slice) -> np.ndarray:
        return booster.inplace_predict(X.iloc[part].to_numpy(), iteration_range=(0, n_trees))

    result = {
        "features": "com vazamento" if cfg["leaky"] else "sem vazamento",
        "train_rows": int(tr.stop - tr.start),
        "n_trees": int(n_trees),
        "scale_pos_weight": params["scale_pos_weight"],
        "booster": booster,
        "test_score": score(splits["test"]),
    }
    if cfg["train"] == "train":
        result["val_score"] = score(splits["val"])
    return result


def shap_importance(booster: xgb.Booster, X_test: pd.DataFrame, y_test: np.ndarray,
                    n_trees: int, sample: int = 3000) -> dict:
    """TreeSHAP do XGBoost (pred_contribs) numa amostra aleatória do teste e nos positivos."""
    rng = np.random.default_rng(SEED)
    idx_all = rng.choice(len(X_test), size=min(sample, len(X_test)), replace=False)
    pos = np.flatnonzero(y_test == 1)
    idx_pos = rng.choice(pos, size=min(sample, len(pos)), replace=False)

    def mean_abs(idx):
        d = xgb.DMatrix(X_test.iloc[idx].to_numpy(), feature_names=list(X_test.columns))
        contrib = booster.predict(d, pred_contribs=True, iteration_range=(0, n_trees))
        return np.abs(contrib[:, :-1]).mean(axis=0)   # última coluna é o viés

    t = time.time()
    imp_all, imp_pos = mean_abs(idx_all), mean_abs(idx_pos)
    print(f"[shap] {len(idx_all)} + {len(idx_pos)} linhas em {time.time() - t:.0f}s")
    rows = sorted(
        ({"feature": f, "mean_abs_shap_random_test": float(a), "mean_abs_shap_test_positives": float(b)}
         for f, a, b in zip(X_test.columns, imp_all, imp_pos)),
        key=lambda r: -r["mean_abs_shap_random_test"],
    )
    return {"method": "xgboost pred_contribs (TreeSHAP exato)", "sample_random_test": int(len(idx_all)),
            "sample_test_positives": int(len(idx_pos)), "features": rows}


def write_interpretability_report(shap: dict, path: Path) -> None:
    """
    Substitui artifacts/interpretability_report.json (o antigo vinha de um modelo
    treinado na tabela de contas, com features que o XGBoost nem usava).
    Mantém a chave global_insights.top_10_features, lida pelo notebook 06.
    """
    top = shap["features"][:10]
    report = {
        "source": "scripts/train_leakfree.py (modelo sem vazamento, artifacts/leakfree/)",
        "model": "XGBoost sem vazamento",
        "method": shap["method"],
        "sample_size": shap["sample_random_test"],
        "importance_metric": "média de |SHAP| numa amostra aleatória do teste (escala log-odds)",
        "global_insights": {
            "top_10_features": [{"feature": r["feature"], "importance": r["mean_abs_shap_random_test"]}
                                for r in top],
            "top_10_features_on_test_positives": [
                {"feature": r["feature"], "importance": r["mean_abs_shap_test_positives"]}
                for r in sorted(shap["features"], key=lambda r: -r["mean_abs_shap_test_positives"])[:10]
            ],
        },
        "previous_report": "A versão anterior apontava Bank ID, Entity ID e Account Number. Ela veio de "
                           "um modelo refeito no notebook 05 sobre a tabela de contas (518.581 linhas, 5 "
                           "colunas), não do XGBoost avaliado. Foi descartada.",
    }
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--nrows", type=int, default=None, help="só para teste rápido do script")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    out_dir = args.out

    t0 = time.time()
    df = load_transactions(RAW)
    if args.nrows:
        df = df.iloc[:args.nrows].reset_index(drop=True)
    df = df.drop(columns=["source", "target", "receiving_currency", "payment_currency", "payment_format"])
    patterns = load_patterns(PATTERNS)
    splits = temporal_split(len(df))
    y = df["is_fraud"].to_numpy().astype(np.int8)
    ts = df["timestamp"]
    print(f"[dados] {len(df):,} linhas em {time.time() - t0:.0f}s")

    split_info = {}
    for part, sl in splits.items():
        yy = y[sl]
        split_info[part] = {
            "rows": int(sl.stop - sl.start), "positives": int(yy.sum()), "positive_rate": float(yy.mean()),
            "first_timestamp": str(ts.iloc[sl.start]), "last_timestamp": str(ts.iloc[sl.stop - 1]),
        }
    test_tail = (ts.iloc[splits["test"]] >= TAIL_START).to_numpy()
    split_info["test"]["rows_after_sep10"] = int(test_tail.sum())
    split_info["test"]["positives_after_sep10"] = int(y[splits["test"]][test_tail].sum())
    print(json.dumps(split_info, indent=1))

    results = {}
    y_test = y[splits["test"]]
    for leaky in (True, False):
        names = [n for n in args.variants if VARIANTS[n]["leaky"] == leaky]
        by_fit = {}
        for n in names:
            fit = slice(0, splits["val"].stop) if VARIANTS[n]["train"] == "train+val" else splits["train"]
            by_fit.setdefault(fit.stop, (fit, []))[1].append(n)
        for fit, group in by_fit.values():
            X = get_features(df, splits, patterns, leaky=leaky, fit_slice=fit)
            for n in group:
                r = train_variant(n, X, y, splits)
                r["test"] = ranking_metrics(y_test, r["test_score"])
                r["test_without_after_sep10"] = ranking_metrics(y_test[~test_tail], r["test_score"][~test_tail])
                if "val_score" in r:
                    r["val"] = ranking_metrics(y[splits["val"]], r["val_score"])
                print(f"[{n}] teste: " + json.dumps({k: round(v, 4) for k, v in r["test"].items()
                                                    if isinstance(v, float)}))
                if n == "safe":
                    r["X_test"] = X.iloc[splits["test"]]
                results[n] = r
            del X

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "description": "XGBoost sem vazamento de dados. Gerado por scripts/train_leakfree.py.",
        "split": split_info,
        "tail_note": "Depois de 2022-09-10 a base tem poucas transações e a maioria é lavagem "
                     "(continuação de padrões já iniciados). Todas caem no teste.",
        "hyperparameters": dict(OLD_PARAMS, max_trees=OLD_N_TREES, early_stopping_rounds=EARLY_STOPPING),
        "features_safe": SAFE_FEATURES,
        "features_removed": LEAKY_EXTRA_FEATURES,
        "variants": {},
    }
    for n, r in results.items():
        report["variants"][n] = {k: r[k] for k in ("features", "train_rows", "n_trees", "scale_pos_weight",
                                                   "test", "test_without_after_sep10") if k in r}
        if "val" in r:
            report["variants"][n]["val"] = r["val"]

    if "safe" in results:
        r = results["safe"]
        y_val = y[splits["val"]]
        iso = IsotonicRegression(out_of_bounds="clip").fit(r["val_score"], y_val)
        cal_val, cal_test = iso.predict(r["val_score"]), iso.predict(r["test_score"])
        thr = cost_threshold(y_val, cal_val)
        report["calibration"] = {
            "method": "isotônica, ajustada só na validação",
            "brier_val_raw": float(brier_score_loss(y_val, r["val_score"])),
            "brier_val_calibrated": float(brier_score_loss(y_val, cal_val)),
            "brier_test_raw": float(brier_score_loss(y_test, r["test_score"])),
            "brier_test_calibrated": float(brier_score_loss(y_test, cal_test)),
        }
        report["threshold"] = {
            "rule": f"minimiza {COST_FP} x FP + {COST_FN} x FN, escolhido só na validação",
            **thr,
            "val": at_threshold(y_val, cal_val, thr["threshold"]),
            "test": at_threshold(y_test, cal_test, thr["threshold"]),
        }

        preds = pd.DataFrame({
            "score": r["test_score"].astype(np.float32),
            "score_calibrated": cal_test.astype(np.float32),
            "label": y_test,
            "after_sep10": test_tail.astype(np.int8),
        })
        pred_path = out_dir / "test_predictions.csv.gz"
        preds.to_csv(pred_path, index=False, float_format="%.7g")
        # As métricas do relatório saem do arquivo salvo (arredondado), para que
        # recompute_metrics.py chegue exatamente nos mesmos números.
        saved = pd.read_csv(pred_path)
        s, lab, tail = saved["score"].to_numpy(), saved["label"].to_numpy(), saved["after_sep10"].to_numpy() == 1
        report["variants"]["safe"]["test"] = ranking_metrics(lab, s)
        report["variants"]["safe"]["test_without_after_sep10"] = ranking_metrics(lab[~tail], s[~tail])
        report["threshold"]["test"] = at_threshold(lab, saved["score_calibrated"].to_numpy(), thr["threshold"])

        shap = shap_importance(r["booster"], r["X_test"], y_test, r["n_trees"])
        (out_dir / "shap_importance.json").write_text(json.dumps(shap, indent=2), encoding="utf-8")
        report_path = ROOT / "artifacts" / "interpretability_report.json" if out_dir == OUT \
            else out_dir / "interpretability_report.json"
        write_interpretability_report(shap, report_path)

        import joblib
        model_out = MODEL_OUT if out_dir == OUT else out_dir / MODEL_OUT.name
        model_out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"booster": r["booster"], "n_trees": r["n_trees"], "features": SAFE_FEATURES,
                     "calibrator": iso, "threshold": thr["threshold"]}, model_out)

    metrics_path = out_dir / ("metrics.json" if "safe" in results else "metrics_partial.json")
    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] {metrics_path} em {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
