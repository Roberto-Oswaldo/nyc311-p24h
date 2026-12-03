# Predicción de cierre en menos de 24 h en solicitudes NYC 311

Actividad por equipos de Intro IA/ML (CUGDL), tema 05. Equipo: _(completar nombres)_

## 1. Objetivo, datos y target

**Objetivo.** Determinar qué modelo de clasificación predice mejor si una solicitud de NYC 311 se cerrará en menos de 24 horas, haciendo la predicción en el momento en que se registra la solicitud y usando solo información disponible hasta esa fecha.

**Fuente de datos.** [NYC 311 Service Requests](https://data.cityofnewyork.us/resource/erm2-nwe9.json) (NYC Open Data, API Socrata). Se usan las solicitudes creadas en enero de 2025 y una muestra determinista (`unique_key` termina en 0, aprox. 10 %). La consulta está en `src/config.py`.

**Target `P_24h`.** Se calcula con `closed_date - created_date`:

- `P_24h = 1` si la solicitud se cerró en menos de 24 h; `P_24h = 0` si tardó 24 h o más.
- Se descartan las solicitudes sin `closed_date` (siguen abiertas al descargar) y las que se cerraron en 150 segundos o menos (como se hizo en clase). Esto sesga un poco la muestra hacia solicitudes ya cerradas; es una limitación.

**Variables.** Solo lo que se conoce al registrar la solicitud: `complaint_type`, `borough`, `open_data_channel_type`, `location_type`, `hour` y `weekday` (estas dos salen de `created_date`). Quedan fuera `closed_date` y cualquier campo posterior al registro.

## 2. Dependencias, datos y reproducción

```bash
pip install -r requirements.txt
python train.py
```

Los datos se descargan solos la primera vez y se guardan en `src/data/nyc311_enero2025.json`. Opcional: definir la variable de entorno `SOCRATA_APP_TOKEN` para evitar límites de la API. Los resultados quedan en `results/` (CSV, matriz de confusión en PNG y `tablas.md` con las tablas de abajo).

Estructura:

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

Se ordenan las solicitudes por `created_date` y se reservan los **últimos 7 días** como prueba final. Con los días anteriores se usa `TimeSeriesSplit` de scikit-learn (ventana expansiva, 4 cortes) aplicado sobre los **días**, para que ningún día quede partido entre entrenamiento y validación.

**Justificación.** La ventana expansiva imita el uso real: en cada fecha el modelo se entrena con todo el pasado disponible y predice el futuro inmediato. Un `train_test_split` aleatorio mezclaría días futuros en el entrenamiento y daría un desempeño demasiado optimista.

**Verificación de etiquetas.** Una solicitud creada en `t` tiene `P_24h` conocida desde `t + 24 h`. Por eso se usa `gap=1` día entre entrenamiento y validación, y `verify_labels` (en `src/validation.py`) comprueba en cada corte que (1) la última solicitud de entrenamiento más 24 h es anterior a la primera predicción y (2) todas las solicitudes con `P_24h = 1` se cerraron antes de esa fecha. Si no se cumple, el código se detiene. La columna «Margen (h)» muestra el margen real de cada corte.

_Pegar aquí la tabla «Cortes temporales» de `results/tablas.md`._

## 4. Modelos e hiperparámetros

Todos usan el mismo preprocesador dentro del `Pipeline` (imputación, one-hot y escalado), que se ajusta solo con el entrenamiento de cada corte. Todos se prueban con los mismos cortes.

| Modelo | Hiperparámetros probados | Ventaja esperada | Limitación posible |
|---|---|---|---|
| Referencia | predice siempre la clase mayoritaria | Punto de comparación mínimo | No usa ninguna variable |
| Regresión logística | `C` ∈ {0.1, 1, 10}; `class_weight` ∈ {None, balanced} | Rápida, interpretable, buena con muchas columnas one-hot | Solo relaciones lineales entre variables |
| Bosque aleatorio | `n_estimators` ∈ {100, 300}; `max_depth` ∈ {10, 20, None}; `min_samples_leaf` ∈ {1, 5} | Captura interacciones (tipo de queja × borough × hora) | Puede sobreajustar categorías raras |
| KNN | `n_neighbors` ∈ {15, 50, 100}; `weights` ∈ {uniform, distance} | Sin supuestos sobre la forma de los datos | Distancias poco informativas con muchas columnas one-hot; lento al predecir |
| SVM (RBF) | `C` ∈ {0.5, 1, 5} | Frontera no lineal | Costoso con muchas filas; sensible a la escala |

_Completar con la justificación del equipo si se cambian las rejillas._

## 5. Métrica principal

**ROC-AUC**, definida antes de comparar. Mide qué tan bien el modelo ordena las solicitudes de más a menos probables de cerrar en menos de 24 h, sin depender de un umbral y sin verse engañada por el balance de clases (la referencia siempre da 0.5). Accuracy, precision, recall y F1 se reportan como métricas secundarias. La matriz de confusión se calcula con el umbral por defecto (0.5).

## 6. Resultados

_Pegar aquí, desde `results/tablas.md`: métricas por corte, resumen entre cortes y resultado final._

**Modelo elegido:** _(completar)_ con configuración _(completar)_.

### Matriz de confusión (bloque de prueba final)

![Matriz de confusión](results/matriz_confusion.png)

La clase positiva es «cierra en menos de 24 h».

- **Falso positivo (predice < 24 h, pero tardó 24 h o más):** se promete o espera una resolución rápida que no llega; la solicitud puede quedarse sin seguimiento.
- **Falso negativo (predice ≥ 24 h, pero cerró rápido):** se marca como lenta una solicitud que se resolvía sola; se gastan recursos de seguimiento o escalamiento sin necesidad.

### Conclusión

_(Completar: qué modelo ganó, cuánto mejora sobre la referencia, qué tan estable fue entre cortes, qué tipo de error domina y limitaciones, como usar solo un mes de datos y solo solicitudes ya cerradas.)_

## 7. Contribuciones

Se obtienen con `git shortlog -sne --all` (ejecutado en la terminal, dentro de la carpeta del repo).

| Integrante | Commits | Contribución sustantiva |
|---|---|---|
| _(nombre)_ | _(n)_ | _(código / diseño de validación / análisis / documentación)_ |

## 8. Opcionales

_(MLflow y/o interfaz gráfica, si se hacen.)_
