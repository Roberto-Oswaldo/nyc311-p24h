# Configuracion de mis variables utilizadas
from pathlib import Path


# General
SEED = 42

# API
API = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
COLUMNS = ["unique_key", "created_date", "closed_date", "complaint_type",
           "borough", "open_data_channel_type", "location_type"]
QUERY = {
    "$select": ",".join(COLUMNS),
    "$where": "created_date >= '2025-01-01T00:00:00' AND "
              "created_date < '2025-02-01T00:00:00' AND unique_key like '%0'",
    "$order": "created_date ASC, unique_key ASC",
}
CACHE = Path(__file__).resolve().parent / "data" / "nyc311_enero2025.json"

# VARIABLES (solo informacion disponible al registrar la solicitud)
CAT_FEATURES = ["complaint_type", "borough", "open_data_channel_type", "location_type", "weekday"]
NUM_FEATURES = ["hour"]
TARGET = "P_24h"

# VALIDACION TEMPORAL
TEST_DAYS = 7          # ultimos dias reservados para la prueba final
N_SPLITS = 4           # cortes de entrenamiento/validacion (ventana expansiva)
GAP_DAYS = 1           # dias que se descartan entre train y valid (>= 24 h)
HORIZON_HOURS = 24     # horizonte del target P_24h

# METRICA PRINCIPAL (definida ANTES de comparar modelos)
PRIMARY_METRIC = "roc_auc"  # ROC-AUC: no depende del umbral ni del balance de clases

# EJECUCION
N_JOBS = -1            # procesos en paralelo (-1 = todos los nucleos)
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

## MLFLOW (Model Versioning) -- opcional, aun no se usa
MLFLOW_TRACKING_URL = "mlruns/"
MLFLOW_EXPERIMENT_NAME = "nyc311_p24h"
