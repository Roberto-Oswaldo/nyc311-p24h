# PARA EL USUARIO
# Ejecutar con:  python train.py

import json

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from src.io import Dataset
from src.config import (SEED, NUM_FEATURES, CAT_FEATURES, TARGET,
                        PRIMARY_METRIC, N_SPLITS, GAP_DAYS, TEST_DAYS, RESULTS_DIR)
from src.validation import (prepare, split_dev_test, build_folds,
                            final_train_idx, describe_splits)
from src.models import get_candidates
from src.evaluation import ModelEvaluation, METRICS

BASELINE = "Referencia (clase mayoritaria)"


def to_md(df: pd.DataFrame, floatfmt: int = 3) -> str:
    """DataFrame -> tabla markdown (sin depender de tabulate)."""
    d = df.copy()
    for c in d.select_dtypes("float").columns:
        d[c] = d[c].map(lambda v: f"{v:.{floatfmt}f}")
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    body = ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def train():
    RESULTS_DIR.mkdir(exist_ok=True)

    # 1) Datos + target P_24h, ordenados por fecha
    df = prepare(Dataset(seed=SEED, num_samples=None).load_df_target())
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]

    # 2) Validacion temporal: prueba final + cortes con ventana expansiva
    dev_idx, test_idx, test_start = split_dev_test(df, TEST_DAYS)
    folds = build_folds(df, dev_idx, N_SPLITS, GAP_DAYS)
    final_train = final_train_idx(df, dev_idx, test_start, GAP_DAYS)
    splits = describe_splits(df, folds, final_train, test_idx)  # tambien verifica etiquetas
    print("\n== Cortes temporales ==")
    print(splits.to_string(index=False))

    # 3) Comparar modelos e hiperparametros con los MISMOS cortes
    candidates = get_candidates()
    ev = ModelEvaluation(X=X, y=y, folds=folds, metric=PRIMARY_METRIC)
    results = ev.cross_validate(candidates)
    summary = ev.summarize(results)
    best = ev.best_per_model(summary)

    print(f"\n== Mejor configuracion por modelo (metrica: {PRIMARY_METRIC}) ==")
    cols = ["model", "config"] + [f"{m}_mean" for m in ["precision", "recall", "f1", "roc_auc"]] \
        + [f"{PRIMARY_METRIC}_std"]
    print(best[cols].to_string(index=False))

    # 4) Elegir modelo (sin considerar la referencia) y evaluarlo en la prueba final
    winner = best[best["model"] != BASELINE].iloc[0]
    print(f"\nModelo elegido: {winner['model']} ({winner['config']})")
    base, _ = candidates[winner["model"]]
    metrics, cm = ev.evaluate_final(base, json.loads(winner["params"]), final_train, test_idx)

    base_b, _ = candidates[BASELINE]
    metrics_b, _ = ev.evaluate_final(base_b, {}, final_train, test_idx)

    final = pd.DataFrame([
        {"Modelo": winner["model"], "Config": winner["config"], **metrics},
        {"Modelo": BASELINE, "Config": "-", **metrics_b},
    ])
    print("\n== Prueba final ==")
    print(final.to_string(index=False))
    print("\nMatriz de confusion (filas = real, columnas = predicho; orden 0, 1):")
    print(cm)

    # 5) Guardar resultados
    disp = ConfusionMatrixDisplay(cm, display_labels=["Tarda >= 24 h (0)", "Cierra < 24 h (1)"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Prueba final: {winner['model']}")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "matriz_confusion.png", dpi=150)
    plt.close(fig)

    splits.to_csv(RESULTS_DIR / "cortes_temporales.csv", index=False)
    results.drop(columns="params").to_csv(RESULTS_DIR / "metricas_por_corte.csv", index=False)
    summary.drop(columns="params").to_csv(RESULTS_DIR / "resumen_configuraciones.csv", index=False)
    final.to_csv(RESULTS_DIR / "resultado_final.csv", index=False)

    # Tablas listas para pegar en el README
    per_fold = results.merge(best[["model", "config"]], on=["model", "config"])
    per_fold = per_fold[["model", "config", "fold"] + METRICS].sort_values(["model", "fold"])
    tn, fp, fn, tp = cm.ravel()
    cm_df = pd.DataFrame({"Predicho 0 (>= 24 h)": [tn, fn], "Predicho 1 (< 24 h)": [fp, tp]},
                         index=["Real 0 (>= 24 h)", "Real 1 (< 24 h)"]).reset_index(names="")
    md = [
        "## Cortes temporales", to_md(splits),
        f"## Metricas por corte (mejor configuracion de cada modelo; principal: {PRIMARY_METRIC})",
        to_md(per_fold),
        "## Resumen (promedio y desviacion entre cortes)", to_md(best.drop(columns="params")),
        "## Resultado final (bloque de prueba)", to_md(final),
        "## Matriz de confusion", to_md(cm_df),
    ]
    (RESULTS_DIR / "tablas.md").write_text("\n\n".join(md), encoding="utf-8")
    print(f"\nResultados guardados en {RESULTS_DIR}")


if __name__ == "__main__":
    train()
