# Predicción de cierre en menos de 24 h en solicitudes NYC 311

Actividad de Intro IA/ML (CUGDL), tema 05: proyecto modular con validación temporal.

**Autor (trabajo individual):** Roberto Oswaldo Bañuelos Gallo

## 1. Objetivo, datos y target

**Objetivo.** Determinar qué modelo de clasificación predice mejor si una solicitud de NYC 311 se cerrará en menos de 24 horas. La predicción se hace en el momento en que se registra la solicitud, y cada modelo se entrena solo con información disponible hasta esa fecha.

**Fuente de datos.** [NYC 311 Service Requests](https://data.cityofnewyork.us/resource/erm2-nwe9.json) (NYC Open Data, API Socrata). Se usan las solicitudes creadas del 1 al 31 de enero de 2025, en una muestra determinista: solo las que tienen un `unique_key` que termina en 0 (aprox. 10 %). La consulta completa está en `src/config.py`.

**Target `P_24h`.** Se calcula con `closed_date - created_date`:

- `P_24h = 1` si la solicitud se cerró en menos de 24 h.
- `P_24h = 0` si tardó 24 h o más.
- Igual que en clase, se descartan las solicitudes sin `closed_date` (siguen abiertas al descargar los datos) y las que se cerraron en 150 segundos o menos.

**Variables.** Solo se usa lo que se conoce al registrar la solicitud: `complaint_type`, `borough`, `open_data_channel_type`, `location_type`, `hour` y `weekday` (estas dos se calculan a partir de `created_date`). Quedan fuera `closed_date` y cualquier campo que se llene después del registro, porque darían la respuesta al modelo.

**Preprocesamiento.** Dentro del `Pipeline`, ajustado solo con el entrenamiento de cada corte: imputación (`KNNImputer` para `hour`, valor constante `sin_dato` para las categóricas), `OneHotEncoder` con `handle_unknown="ignore"` y `StandardScaler` para `hour`.

## 2. Dependencias, datos y reproducción

```bash
pip install -r requirements.txt
python train.py
```

- Las dependencias están en `requirements.txt` (pandas, numpy, scikit-learn, requests, matplotlib, joblib).
- Los datos se descargan solos de la API la primera vez que se corre `train.py` y se guardan en `src/data/nyc311_enero2025.json`. Opcional: definir la variable de entorno `SOCRATA_APP_TOKEN` para evitar límites de la API.
- El experimento completo tarda unos 2 minutos en una laptop con 12 procesos en paralelo.
- Los resultados se guardan en `results/`: CSV con todas las métricas, `tablas.md` y `matriz_confusion.png`.

Estructura del código:

```
train.py              # corre todo el experimento
src/config.py         # parámetros (fechas, cortes, métrica)
src/io.py             # descarga y carga de datos
src/target.py         # construcción de P_24h
src/preprocessor.py   # imputación, codificación y escalado
src/validation.py     # prueba final, cortes temporales y verificación de etiquetas
src/models.py         # modelos y rejillas de hiperparámetros
src/evaluation.py     # validación, métricas y selección
```

## 3. Validación temporal

Las solicitudes se ordenan por `created_date` y los **últimos 7 días (25 al 31 de enero)** se reservan como prueba final. Con los días anteriores se usa `TimeSeriesSplit` de scikit-learn (ventana expansiva, 4 cortes), aplicado sobre los **días** para que ningún día quede partido entre entrenamiento y validación.

**Por qué esta elección.** La ventana expansiva imita el uso real: en cada fecha el modelo se entrena con todo el pasado disponible y predice el futuro inmediato. Un `train_test_split` aleatorio (como en la actividad anterior) mezclaría días futuros en el entrenamiento y daría un desempeño demasiado optimista. Se eligieron 4 cortes (el mínimo pedido es 3) para tener una idea de qué tan estable es cada modelo, sin que el primer corte se quede con muy pocos datos.

**Cómo se verificó que las etiquetas ya se conocían.** Una solicitud creada en el momento `t` tiene su etiqueta `P_24h` definida desde `t + 24 h`: si ya se cerró antes, es 1, y si no, es 0. Por eso:

1. Se deja un `gap` de 1 día entre entrenamiento y validación (y entre desarrollo y prueba final).
2. La función `verify_labels` (en `src/validation.py`) comprueba en cada corte que la última solicitud de entrenamiento más 24 h es anterior a la primera predicción, y que todas las solicitudes de entrenamiento con `P_24h = 1` ya estaban cerradas en esa fecha. Si algo no se cumple, el programa se detiene con un error.

La columna «Margen (h)» de la tabla muestra el margen real entre la última solicitud de entrenamiento y la primera predicción: es de 24 h o más en todos los cortes. El modelo final se entrena con los días del 1 al 23 de enero, y el 24 se descarta por este mismo motivo.

| Corte | Train desde | Train hasta | N train | % cierre <24 h (train) | Eval desde | Eval hasta | N eval | % cierre <24 h (eval) | Margen (h) |
|---|---|---|---|---|---|---|---|---|---|
| Corte 1 | 2025-01-01 | 2025-01-07 | 8,794 | 61.9 | 2025-01-09 | 2025-01-12 | 5,113 | 64.2 | 24.0 |
| Corte 2 | 2025-01-01 | 2025-01-11 | 14,056 | 60.6 | 2025-01-13 | 2025-01-16 | 4,243 | 55.1 | 24.0 |
| Corte 3 | 2025-01-01 | 2025-01-15 | 18,440 | 60.8 | 2025-01-17 | 2025-01-20 | 3,362 | 53.8 | 24.0 |
| Corte 4 | 2025-01-01 | 2025-01-19 | 21,889 | 59.8 | 2025-01-21 | 2025-01-24 | 4,961 | 43.9 | 24.1 |
| Prueba final | 2025-01-01 | 2025-01-23 | 26,573 | 56.4 | 2025-01-25 | 2025-01-31 | 6,141 | 57.1 | 24.0 |

El porcentaje de solicitudes que cierran en menos de 24 h cambia bastante entre cortes (de 64.2 % a 43.9 %), lo cual hay que tener presente al leer los resultados.

## 4. Modelos e hiperparámetros

Todos los modelos usan el mismo preprocesador dentro del `Pipeline` y se prueban exactamente con los mismos cortes temporales. En total se evaluaron 28 combinaciones de modelo y configuración, cada una en 4 cortes (112 ajustes).

| Modelo | Hiperparámetros probados | Ventaja esperada | Limitación posible |
|---|---|---|---|
| Referencia | predice siempre la clase mayoritaria del entrenamiento | Punto de comparación mínimo | No usa ninguna variable |
| Regresión logística | `C` ∈ {0.1, 1, 10}; `class_weight` ∈ {None, balanced} | Rápida, interpretable y adecuada con muchas columnas one-hot | Solo relaciones lineales; no captura interacciones |
| Bosque aleatorio | `n_estimators` ∈ {100, 300}; `max_depth` ∈ {10, 20, None}; `min_samples_leaf` ∈ {1, 5} | Captura interacciones entre tipo de queja, borough y hora | Puede sobreajustar categorías poco frecuentes |
| KNN | `n_neighbors` ∈ {15, 50, 100}; `weights` ∈ {uniform, distance} | No supone una forma concreta para los datos | Las distancias son poco informativas con tantas columnas one-hot; lento al predecir |
| SVM (kernel RBF) | `C` ∈ {0.5, 1, 5} | Frontera de decisión no lineal | Costoso con muchas filas; sensible a la escala |

**Qué se observó con los hiperparámetros** (promedios de ROC-AUC entre cortes):

- **Bosque aleatorio:** `min_samples_leaf=5` ayudó claramente. Con `max_depth=None`, subió de 0.916 (hojas de 1) a 0.940 (hojas de 5). Es decir, regularizar el bosque evitó que memorizara combinaciones raras. El número de árboles (100 o 300) casi no cambió el resultado.
- **Regresión logística:** `C` casi no importa (0.932 con `C=0.1` contra 0.935 con `C=10`). `class_weight="balanced"` bajó un poco el ROC-AUC y cambió el balance entre precision y recall (más precision, menos recall).
- **KNN:** `weights="uniform"` fue mejor que `"distance"` por unos 0.03 de ROC-AUC. El mejor `k` fue 50 (0.921), con poca diferencia frente a 15 y 100.
- **SVM:** el `C` más pequeño probado (0.5) fue el mejor (0.927), y al subirlo el resultado bajó (0.925 con `C=1` y 0.919 con `C=5`).

## 5. Métrica principal

La métrica principal es el **ROC-AUC**, y se definió antes de comparar los modelos (está en `PRIMARY_METRIC`, en `src/config.py`). Se eligió porque:

- Mide qué tan bien el modelo ordena las solicitudes, de las más a las menos probables de cerrar en menos de 24 h, sin depender de un umbral de decisión.
- No la engaña el balance de clases, que aquí cambia entre cortes. La referencia que siempre predice la clase mayoritaria obtiene exactamente 0.5, así que es fácil ver cuánto aporta un modelo.
- Accuracy y F1 se reportan como métricas secundarias, pero ambos dependen del balance de clases: por ejemplo, la referencia saca F1 de 0.61 a 0.78 entre cortes solo por predecir siempre «cierra rápido».

## 6. Resultados

### Métricas por corte

Mejor configuración de cada modelo (la elegida por ROC-AUC promedio):

| Modelo | Configuración | Corte | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Bosque aleatorio | max_depth=None, min_samples_leaf=5, n_estimators=100 | Corte 1 | 0.910 | 0.958 | 0.900 | 0.928 | 0.962 |
| Bosque aleatorio | max_depth=None, min_samples_leaf=5, n_estimators=100 | Corte 2 | 0.858 | 0.943 | 0.791 | 0.860 | 0.935 |
| Bosque aleatorio | max_depth=None, min_samples_leaf=5, n_estimators=100 | Corte 3 | 0.888 | 0.950 | 0.836 | 0.889 | 0.941 |
| Bosque aleatorio | max_depth=None, min_samples_leaf=5, n_estimators=100 | Corte 4 | 0.878 | 0.948 | 0.765 | 0.847 | 0.922 |
| Regresion logistica | C=10, class_weight=None | Corte 1 | 0.917 | 0.953 | 0.916 | 0.934 | 0.959 |
| Regresion logistica | C=10, class_weight=None | Corte 2 | 0.862 | 0.938 | 0.803 | 0.866 | 0.925 |
| Regresion logistica | C=10, class_weight=None | Corte 3 | 0.886 | 0.925 | 0.857 | 0.890 | 0.944 |
| Regresion logistica | C=10, class_weight=None | Corte 4 | 0.879 | 0.952 | 0.763 | 0.847 | 0.913 |
| SVM (RBF) | C=0.5 | Corte 1 | 0.886 | 0.962 | 0.857 | 0.906 | 0.943 |
| SVM (RBF) | C=0.5 | Corte 2 | 0.872 | 0.939 | 0.820 | 0.876 | 0.923 |
| SVM (RBF) | C=0.5 | Corte 3 | 0.890 | 0.936 | 0.854 | 0.893 | 0.929 |
| SVM (RBF) | C=0.5 | Corte 4 | 0.884 | 0.953 | 0.775 | 0.855 | 0.914 |
| KNN | n_neighbors=50, weights=uniform | Corte 1 | 0.866 | 0.939 | 0.847 | 0.890 | 0.912 |
| KNN | n_neighbors=50, weights=uniform | Corte 2 | 0.852 | 0.931 | 0.790 | 0.854 | 0.926 |
| KNN | n_neighbors=50, weights=uniform | Corte 3 | 0.868 | 0.905 | 0.844 | 0.873 | 0.935 |
| KNN | n_neighbors=50, weights=uniform | Corte 4 | 0.862 | 0.907 | 0.763 | 0.829 | 0.913 |
| Referencia (clase mayoritaria) | - | Corte 1 | 0.642 | 0.642 | 1.000 | 0.782 | 0.500 |
| Referencia (clase mayoritaria) | - | Corte 2 | 0.551 | 0.551 | 1.000 | 0.711 | 0.500 |
| Referencia (clase mayoritaria) | - | Corte 3 | 0.538 | 0.538 | 1.000 | 0.700 | 0.500 |
| Referencia (clase mayoritaria) | - | Corte 4 | 0.439 | 0.439 | 1.000 | 0.610 | 0.500 |

### Resumen entre cortes

Promedio y desviación estándar entre los 4 cortes, ordenado por ROC-AUC:

| Modelo | Configuración | ROC-AUC (prom ± std) | F1 (prom ± std) | Precision | Recall | Accuracy |
|---|---|---|---|---|---|---|
| Bosque aleatorio | max_depth=None, min_samples_leaf=5, n_estimators=100 | 0.940 ± 0.017 | 0.881 ± 0.036 | 0.950 | 0.823 | 0.884 |
| Regresion logistica | C=10, class_weight=None | 0.935 ± 0.020 | 0.884 ± 0.038 | 0.942 | 0.835 | 0.886 |
| SVM (RBF) | C=0.5 | 0.927 ± 0.012 | 0.882 ± 0.022 | 0.947 | 0.826 | 0.883 |
| KNN | n_neighbors=50, weights=uniform | 0.921 ± 0.011 | 0.862 ± 0.026 | 0.920 | 0.811 | 0.862 |
| Referencia (clase mayoritaria) | - | 0.500 ± 0.000 | 0.701 ± 0.071 | 0.543 | 1.000 | 0.543 |

### Modelo elegido

El **bosque aleatorio** con `max_depth=None`, `min_samples_leaf=5` y `n_estimators=100` tuvo el mayor ROC-AUC promedio (0.940). Se elige este modelo y esta configuración.

### Resultado final en el bloque de prueba (25 al 31 de enero)

El modelo elegido se reentrenó con los días 1 al 23 de enero (26,573 solicitudes) y se evaluó en las 6,141 solicitudes del bloque final, que no se usó para elegir nada. La referencia se muestra solo para comparar.

| Modelo | Config | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Bosque aleatorio | max_depth=None, min_samples_leaf=5, n_estimators=100 | 0.862 | 0.942 | 0.808 | 0.870 | 0.932 |
| Referencia (clase mayoritaria) | - | 0.571 | 0.571 | 1.000 | 0.727 | 0.500 |

### Matriz de confusión (bloque de prueba final)

![Matriz de confusión](results/matriz_confusion.png)

| | Predicho 0 (tarda ≥ 24 h) | Predicho 1 (cierra < 24 h) |
|---|---|---|
| **Real 0 (tarda ≥ 24 h)** | 2,460 (verdaderos negativos) | 173 (falsos positivos) |
| **Real 1 (cierra < 24 h)** | 674 (falsos negativos) | 2,834 (verdaderos positivos) |

La clase positiva es «cierra en menos de 24 h». Qué significa cada error en este problema:

- **Falso positivo (173 casos, 6.6 % de las solicitudes lentas):** el modelo dijo que se cerraría rápido, pero tardó 24 h o más. Es el error más costoso en la práctica, porque se confía en que la solicitud se resolverá sola y puede quedarse sin seguimiento aunque en realidad esté atorada.
- **Falso negativo (674 casos, 19.2 % de las solicitudes rápidas):** el modelo dijo que tardaría, pero se cerró en menos de 24 h. Es un error más barato: se marca como lenta una solicitud que se resolvió sola y se gasta algo de atención o seguimiento sin necesidad.

### Conclusión

El bosque aleatorio resultó el mejor modelo, con ROC-AUC de 0.940 en promedio entre cortes y 0.932 en el bloque de prueba final. El resultado de la prueba final es muy parecido al de la validación, lo que indica que la selección no sobreajustó los cortes. Todos los modelos con variables superan por mucho a la referencia (0.5), así que el tipo de queja, el borough, el canal y el momento del registro sí aportan información para predecir el tiempo de cierre.

Hay que ser cuidadoso con la comparación: la diferencia entre el bosque (0.940) y la regresión logística (0.935) es de apenas 0.005, mucho menor que la variación entre cortes (± 0.02), así que no se puede afirmar que uno sea mejor que el otro. Una regresión logística, más simple y rápida, rinde casi igual. KNN fue el más débil de los modelos (0.921), aunque también fue de los más estables entre cortes.

En el bloque final, el modelo tiene precision de 0.942 y recall de 0.808: casi nunca promete un cierre rápido que no ocurre, pero deja pasar bastantes cierres rápidos. Esto se ve además en que el recall baja en los cortes 2 y 4. En el corte 4 la proporción de solicitudes que cierran rápido cae a 43.9 %, y el desempeño de todos los modelos baja un poco, lo que sugiere que el comportamiento del servicio cambia con el tiempo. No se probó mover el umbral de decisión (se usó el predeterminado de 0.5), y bajarlo sería una forma de subir el recall a costa de la precision.

**Limitaciones:**

- Solo se usó un mes de datos (enero de 2025) y una muestra de aproximadamente 10 % de las solicitudes. No se sabe si el resultado se mantiene en otras épocas del año.
- El target se calcula solo con solicitudes que ya tienen `closed_date` al momento de descargar los datos, y se descartaron las que se cerraron en 150 segundos o menos. Las solicitudes que siguen abiertas quedan fuera, lo que sesga un poco la muestra.
- Los hiperparámetros se eligieron con los mismos cortes en los que se reporta el desempeño por corte, así que esos promedios son algo optimistas. Por eso la prueba final, que no se usó para elegir, es la cifra más confiable.
- Solo se usaron las variables de la clase (tipo de queja, borough, canal, tipo de ubicación, hora y día de la semana). Variables como la agencia o la zona más fina podrían mejorar el modelo.

## 7. Contribuciones

| Integrante | Commits | Contribución sustantiva |
|---|---|---|
| Roberto Oswaldo Bañuelos Gallo | Todos los del repositorio (`git shortlog -sne --all`) | Trabajo individual: diseño de la validación temporal, código modular, selección de modelos, análisis de resultados y documentación |

## 8. Opcionales

No se incluyeron versionamiento con MLflow ni interfaz gráfica.
