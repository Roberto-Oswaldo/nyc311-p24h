# Modelos candidatos y sus rejillas de hiperparametros

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src.preprocessor import build_preprocessor
from src.config import SEED


def _pipe(model) -> Pipeline:
    # El preprocesador se ajusta SOLO con el train de cada corte (dentro del Pipeline)
    return Pipeline([("preprocessor", build_preprocessor()), ("model", model)])


def get_candidates() -> dict:
    """
    Returns: {nombre: (pipeline, param_grid)}
    Todos los modelos se prueban con los mismos cortes temporales.
    """
    return {
        "Referencia (clase mayoritaria)": (
            _pipe(DummyClassifier(strategy="most_frequent")),
            {},
        ),
        "Regresion logistica": (
            _pipe(LogisticRegression(max_iter=1000, solver="lbfgs")),
            {
                "model__C": [0.1, 1, 10],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "Bosque aleatorio": (
            _pipe(RandomForestClassifier(random_state=SEED, n_jobs=1)),
            {
                "model__n_estimators": [100, 300],
                "model__max_depth": [10, 20, None],
                "model__min_samples_leaf": [1, 5],
            },
        ),
        "KNN": (
            _pipe(KNeighborsClassifier()),
            {
                "model__n_neighbors": [15, 50, 100],
                "model__weights": ["uniform", "distance"],
            },
        ),
        "SVM (RBF)": (
            _pipe(SVC(kernel="rbf", gamma="scale")),
            {
                "model__C": [0.5, 1, 5],
            },
        ),
    }
