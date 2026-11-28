"""
Recalcula as métricas do README a partir das previsões salvas no teste temporal.

Uso:
    git lfs pull --include="artifacts/tabular_predictions.csv"   # só para o "antes"
    python scripts/recompute_metrics.py

Duas fontes, o mesmo teste (os 20% de transações mais recentes):

- antes:  artifacts/tabular_predictions.csv (modelo antigo, com vazamento),
          comparado com artifacts/competition_results.json.
- depois: artifacts/leakfree/test_predictions.csv.gz (modelo sem vazamento,
          scripts/train_leakfree.py), comparado com artifacts/leakfree/metrics.json.

Mostra também cada modelo sem a "cauda" do teste (transações depois de
2022-09-10, poucas e quase todas lavagem). Sai com erro se algum número
recalculado divergir do JSON correspondente.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
OLD_PREDICTIONS = ROOT / "artifacts" / "tabular_predictions.csv"
OLD_REFERENCE = ROOT / "artifacts" / "competition_results.json"
NEW_PREDICTIONS = ROOT / "artifacts" / "leakfree" / "test_predictions.csv.gz"
NEW_REFERENCE = ROOT / "artifacts" / "leakfree" / "metrics.json"
TOLERANCE = 1e-6

NAMES = ["pr_auc", "roc_auc", "precision@100", "precision@500", "recall_at_5pct_fpr"]


def metrics(y: np.ndarray, score: np.ndarray) -> dict:
    top = y[np.argsort(-score, kind="stable")]
    fpr, tpr, _ = roc_curve(y, score)
    return {
        "positives": int(y.sum()),
        "pr_auc": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score),
        "precision@100": top[:100].mean(),
        "precision@500": top[:500].mean(),
        "recall_at_5pct_fpr": tpr[fpr <= 0.05].max(),
    }


def check(label: str, got: dict, expected: dict, names) -> bool:
    ok = True
    for name in names:
        match = abs(got[name] - expected[name]) <= TOLERANCE
        ok &= match
        if not match:
            print(f"  DIVERGE {label} {name}: recalculado={got[name]:.6f} json={expected[name]:.6f}")
    return ok


def main() -> int:
    ok = True
    new_ref = json.loads(NEW_REFERENCE.read_text(encoding="utf-8"))
    n_tail = new_ref["split"]["test"]["rows_after_sep10"]

    new = pd.read_csv(NEW_PREDICTIONS)
    y_new, s_new = new["label"].to_numpy(), new["score"].to_numpy()
    tail_new = new["after_sep10"].to_numpy() == 1
    after = metrics(y_new, s_new)
    after_no_tail = metrics(y_new[~tail_new], s_new[~tail_new])
    ref_safe = new_ref["variants"]["safe"]
    ok &= check("depois", after, ref_safe["test"], NAMES)
    ok &= check("depois sem cauda", after_no_tail, ref_safe["test_without_after_sep10"], NAMES)

    thr = new_ref["threshold"]
    alerts = new["score_calibrated"].to_numpy() >= thr["threshold"]
    tp = int((alerts & (y_new == 1)).sum())
    ok &= bool(alerts.sum() == thr["test"]["alerts"]) and tp == thr["test"]["true_positives"]

    before = before_no_tail = None
    if OLD_PREDICTIONS.exists() and OLD_PREDICTIONS.stat().st_size > 1000:
        old = pd.read_csv(OLD_PREDICTIONS, index_col=0)
        y_old, s_old = old["True_Label"].to_numpy(), old["Tabular_Prediction"].to_numpy()
        # O índice é a posição na base ordenada pelo tempo: as últimas n_tail linhas são a cauda.
        tail_old = old.index.to_numpy() >= old.index.max() + 1 - n_tail
        before = metrics(y_old, s_old)
        before_no_tail = metrics(y_old[~tail_old], s_old[~tail_old])
        reference = next(m for m in json.loads(OLD_REFERENCE.read_text())["all_models"]
                         if m["model"] == "XGBoost")
        ok &= check("antes", before, reference, ["pr_auc", "roc_auc", "precision@100", "precision@500"])
        ok &= int(y_old[tail_old].sum()) == new_ref["split"]["test"]["positives_after_sep10"]
    else:
        print("Previsões antigas não baixadas (git lfs pull); mostrando só o 'depois'.\n")

    print(f"Teste: {len(y_new):,} transações, {int(y_new.sum()):,} lavagens ({y_new.mean():.3%}); "
          f"cauda depois de 10/09: {int(tail_new.sum()):,} transações, {int(y_new[tail_new].sum())} lavagens\n")
    header = f"{'métrica':22s}{'antes':>10s}{'depois':>10s}   {'antes s/ cauda':>15s}{'depois s/ cauda':>16s}"
    print(header)
    print("-" * len(header))
    for name in NAMES:
        b = f"{before[name]:.4f}" if before else "-"
        bn = f"{before_no_tail[name]:.4f}" if before_no_tail else "-"
        print(f"{name:22s}{b:>10s}{after[name]:>10.4f}   {bn:>15s}{after_no_tail[name]:>16.4f}")

    t = thr["test"]
    print(f"\nLimiar por custo (escolhido na validação, aplicado no teste): {thr['threshold']:.4f}")
    print(f"  alertas={t['alerts']:,}  lavagens pegas={t['true_positives']:,}  "
          f"precisão={t['precision']:.3f}  recall={t['recall']:.3f}")
    print("\nok: tudo bate com os JSON" if ok else "\nDIVERGE: algum número não bate")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
