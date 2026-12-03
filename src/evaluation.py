import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

from src.config import PRIMARY_METRIC, N_JOBS

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def _scores(model, X):
    """Puntaje continuo de la clase 1 (para ROC-AUC)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def compute_metrics(model, X, y_true) -> dict:
    y_pred = model.predict(X)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    try:
        out["roc_auc"] = roc_auc_score(y_true, _scores(model, X))
    except (ValueError, TypeError):
        out["roc_auc"] = np.nan
    return out


def _config_label(params: dict) -> str:
    if not params:
        return "-"
    return ", ".join(f"{k.replace('model__', '')}={v}" for k, v in params.items())


def _fit_eval(name, base, params, fold, X, y):
    """Entrena un pipeline en el train del corte y lo evalua en su valid."""
    model = clone(base).set_params(**params)
    model.fit(X.loc[fold.train_idx], y.loc[fold.train_idx])
    m = compute_metrics(model, X.loc[fold.valid_idx], y.loc[fold.valid_idx])
    return {"model": name, "config": _config_label(params),
            "params": json.dumps(params, default=str), "fold": fold.name, **m}


class ModelEvaluation:
    """
    Argumentos:
        X - Matriz de caracteristicas (variables, columnas)
        y - Vector target
        folds - lista de cortes temporales (src.validation.Fold)
        metric - metrica principal para elegir el modelo
    """

    def __init__(self, X: pd.DataFrame, y: pd.Series, folds,
                 metric: str = PRIMARY_METRIC, n_jobs: int = N_JOBS):
        self.X, self.y, self.folds = X, y, folds
        self.metric = metric
        self.n_jobs = n_jobs

    def cross_validate(self, candidates: dict) -> pd.DataFrame:
        """Todas las configuraciones x todos los cortes. Una fila por combinacion."""
        jobs = []
        for name, (base, grid) in candidates.items():
            for params in ParameterGrid(grid):
                for fold in self.folds:
                    jobs.append((name, base, params, fold))
        print(f"Ajustando {len(jobs)} combinaciones (modelo x config x corte)...")
        rows = Parallel(n_jobs=self.n_jobs, verbose=5)(
            delayed(_fit_eval)(n, b, p, f, self.X, self.y) for n, b, p, f in jobs)
        return pd.DataFrame(rows)

    def summarize(self, results: pd.DataFrame) -> pd.DataFrame:
        """Promedio y desviacion por (modelo, config) sobre los cortes."""
        g = results.groupby(["model", "config", "params"], sort=False)[METRICS]
        s = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).reset_index()
        return s.sort_values(f"{self.metric}_mean", ascending=False).reset_index(drop=True)

    def best_per_model(self, summary: pd.DataFrame) -> pd.DataFrame:
        col = f"{self.metric}_mean"
        idx = summary.groupby("model")[col].idxmax()
        return summary.loc[idx].sort_values(col, ascending=False).reset_index(drop=True)

    def evaluate_final(self, base, params: dict, train_idx, test_idx):
        """Entrena con todo el desarrollo (menos el gap) y evalua en la prueba."""
        model = clone(base).set_params(**params)
        model.fit(self.X.loc[train_idx], self.y.loc[train_idx])
        metrics = compute_metrics(model, self.X.loc[test_idx], self.y.loc[test_idx])
        cm = confusion_matrix(self.y.loc[test_idx], model.predict(self.X.loc[test_idx]),
                              labels=[0, 1])
        return metrics, cm
