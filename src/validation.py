# Validacion temporal: bloque de prueba final + cortes con ventana expansiva

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.config import TARGET, TEST_DAYS, N_SPLITS, GAP_DAYS, HORIZON_HOURS


@dataclass
class Fold:
    """Un corte: indices (del DataFrame) de entrenamiento y validacion."""
    name: str
    train_idx: np.ndarray
    valid_idx: np.ndarray


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena por fecha de creacion y agrega la columna 'day' (dia calendario)."""
    df = df.sort_values(["created_date", "unique_key"]).reset_index(drop=True)
    df["day"] = df["created_date"].dt.normalize()
    return df


def split_dev_test(df: pd.DataFrame, test_days: int = TEST_DAYS):
    """
    Reserva los ultimos `test_days` dias como set de prueba final.

    Returns: (dev_idx, test_idx, test_start)
    """
    last_day = df["day"].max()
    test_start = last_day - pd.Timedelta(days=test_days - 1)
    dev_idx = df.index[df["day"] < test_start].to_numpy()
    test_idx = df.index[df["day"] >= test_start].to_numpy()
    return dev_idx, test_idx, test_start


def build_folds(df: pd.DataFrame, dev_idx: np.ndarray,
                n_splits: int = N_SPLITS, gap_days: int = GAP_DAYS):
    """
    TimeSeriesSplit (ventana expansiva) aplicado sobre los DIAS del periodo de
    desarrollo, para que ningun dia quede partido entre train y valid.
    El parametro gap descarta `gap_days` dias entre ambos: asi las solicitudes
    de entrenamiento ya tienen su etiqueta P_24h conocida cuando empieza valid.
    """
    dev = df.loc[dev_idx]
    days = np.sort(dev["day"].unique())
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap_days)

    folds = []
    for i, (tr_d, va_d) in enumerate(tscv.split(days), start=1):
        tr_mask = dev["day"].isin(days[tr_d])
        va_mask = dev["day"].isin(days[va_d])
        folds.append(Fold(
            name=f"Corte {i}",
            train_idx=dev.index[tr_mask].to_numpy(),
            valid_idx=dev.index[va_mask].to_numpy(),
        ))
    return folds


def final_train_idx(df: pd.DataFrame, dev_idx: np.ndarray, test_start,
                    gap_days: int = GAP_DAYS) -> np.ndarray:
    """Entrenamiento del modelo final: todo el desarrollo menos el gap."""
    dev = df.loc[dev_idx]
    limit = test_start - pd.Timedelta(days=gap_days)
    return dev.index[dev["day"] < limit].to_numpy()


def verify_labels(df: pd.DataFrame, train_idx: np.ndarray, eval_idx: np.ndarray):
    """
    Verifica que las etiquetas de entrenamiento ya se conocian cuando empieza
    el periodo que se va a predecir. Lanza AssertionError si no es asi.

    Una solicitud creada en t tiene P_24h conocida desde t + 24 h, asi que:
      1) la ultima solicitud de train + 24 h debe ser <= la primera prediccion;
      2) las solicitudes con P_24h = 1 deben haberse cerrado antes de esa fecha.
    """
    horizon = pd.Timedelta(hours=HORIZON_HOURS)
    train = df.loc[train_idx]
    first_pred = df.loc[eval_idx, "created_date"].min()
    last_train = train["created_date"].max()

    ok_1 = last_train + horizon <= first_pred
    ok_2 = (train.loc[train[TARGET] == 1, "closed_date"] <= first_pred).all()
    assert ok_1, (f"Fuga: train llega a {last_train} y la primera prediccion "
                  f"es {first_pred} (menos de {HORIZON_HOURS} h).")
    assert ok_2, "Fuga: hay positivos en train cerrados despues del corte."
    return {"ultima_train": last_train, "primera_prediccion": first_pred,
            "horas_de_margen": (first_pred - last_train).total_seconds() / 3600}


def describe_splits(df: pd.DataFrame, folds, final_train, test_idx) -> pd.DataFrame:
    """Tabla con fechas y tamano de cada corte, incluido el bloque final."""
    def row(name, tr, ev):
        t, e = df.loc[tr], df.loc[ev]
        check = verify_labels(df, tr, ev)
        return {
            "Corte": name,
            "Train desde": t["created_date"].min().date(),
            "Train hasta": t["created_date"].max().date(),
            "N train": len(t),
            "% P_24h=1 train": round(100 * t[TARGET].mean(), 1),
            "Eval desde": e["created_date"].min().date(),
            "Eval hasta": e["created_date"].max().date(),
            "N eval": len(e),
            "% P_24h=1 eval": round(100 * e[TARGET].mean(), 1),
            "Margen (h)": round(check["horas_de_margen"], 1),
        }

    rows = [row(f.name, f.train_idx, f.valid_idx) for f in folds]
    rows.append(row("Prueba final", final_train, test_idx))
    return pd.DataFrame(rows)
