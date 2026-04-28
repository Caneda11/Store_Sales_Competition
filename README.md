# 🛒 Store Sales — Time Series Forecasting

Solución para la competición [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) de Kaggle.

**Métrica**: RMSLE (Root Mean Squared Logarithmic Error) — cuanto más bajo, mejor.

---

## 📊 Resultados

| Versión | RMSLE Local | RMSLE Kaggle | Descripción |
|---|---|---|---|
| Baseline (media móvil) | 0.5209 | 0.4446 | Media por (tienda, familia, dow) últimas 8 semanas |
| LightGBM v1 | 0.4089 | — | 29 features + lr=0.1 |
| LightGBM v3 | 0.4068 | 0.4843 | lr=0.03, min_data=100 + retrain full |
| **Multi-fold limpio** | **0.3960** | — | 4 folds en 2017, std=0.0085 |

**Lecciones aprendidas**:
- El fold de agosto-2016 estaba contaminado (tiendas 18 y 25 cerradas). Excluirlo del multi-fold reveló una estimación local real de ~0.396.
- El "retrain con todo" + lr bajo causó degradación en el score público.
- Añadir features ruidosas (distancias a festivos, target encoding sin ventana temporal) empeoró el RMSLE.

---

## 🗂️ Estructura del proyecto

```
store-sales-forecasting/
├── src/
│   ├── config.py          # Paths, parámetros, constantes
│   ├── features.py        # Todo el feature engineering
│   ├── model.py           # Entrenamiento, validación, predicción
│   └── utils.py           # RMSLE, helpers
├── notebooks/
│   └── 01_eda.ipynb       # Exploración de datos
├── data/                  # Aquí van los CSVs de Kaggle (no en git)
├── submissions/           # CSVs de submission generados
├── docs/
│   └── experiment_log.md  # Registro de experimentos
├── main.py                # Punto de entrada
├── requirements.txt
└── .gitignore
```

---

## 🚀 Cómo usar

### 1. Clonar y preparar entorno

```bash
git clone https://github.com/TU_USUARIO/store-sales-forecasting.git
cd store-sales-forecasting
pip install -r requirements.txt
```

### 2. Descargar datos

Descarga los datos desde [Kaggle](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) y colócalos en la carpeta `data/`:

```
data/
├── train.csv
├── test.csv
├── stores.csv
├── oil.csv
├── holidays_events.csv
├── transactions.csv
└── sample_submission.csv
```

### 3. Ejecutar el pipeline completo

```bash
python main.py
```

Esto genera `submissions/submission_lgbm.csv` listo para subir a Kaggle.

### 4. Opciones avanzadas

```bash
# Ejecutar con validación multi-fold (más lento pero más fiable)
python main.py --mode multifold

# Solo validación local sin generar submission
python main.py --mode validate

# Generar submission sin reentrenar (usa modelo guardado)
python main.py --mode predict
```

---

## 🔬 El problema

Predecir las ventas de **1.782 series temporales** simultáneas:
- **54 tiendas** de Corporación Favorita (Ecuador)
- **33 familias** de producto (BEVERAGES, PRODUCE, GROCERY I...)
- **16 días** de horizonte (test)

Métricamente: **RMSLE** penaliza más subestimar que sobreestimar y maneja bien el rango asimétrico de ventas (0 a 124.717 unidades).

---

## 🧠 Decisiones técnicas clave

### ¿Por qué `log1p(sales)` como target?
RMSLE es RMSE en escala logarítmica. Entrenar sobre `log1p(sales)` con objetivo MSE es equivalente a optimizar directamente la métrica de la competición.

### ¿Por qué lags >= 16?
El horizonte de predicción es 16 días. Usar `lag_7` implicaría usar ventas del propio test (que no tenemos): **data leakage**. Todos los lags de sales deben ser >= 16 días.

### ¿Por qué descartar el fold de agosto-2016?
Las tiendas 18 y 25 estuvieron cerradas durante ese periodo (~2-3 meses). El modelo no puede aprender a predecir cierres de tiendas, por lo que ese fold introduce ruido estructural en la validación.

### ¿Por qué no usar `transactions`?
Las transacciones solo están disponibles en el train (hasta 15-ago-2017). Usarlas como feature directa causaría leakage en el test. Solo sirven para EDA.

---

## 📈 Features utilizadas (30 en total)

**Calendario**: `dow`, `day`, `month`, `year`, `week`, `is_weekend`, `is_payday`, `earthquake`

**Petróleo**: `dcoilwtico`, `oil_ma_28`

**Tienda**: `store_nbr`, `city`, `state`, `type`, `cluster`

**Festivos**: `is_nat_hol`, `is_reg_hol`, `is_loc_hol`, `is_holiday`

**Lags de ventas**: `sales_lag_16`, `sales_lag_30`, `sales_lag_60`

**Rolling de ventas** (sobre serie shifted-16): `sales_roll_3`, `sales_roll_7`, `sales_roll_14`, `sales_roll_28`

**Promociones**: `onpromotion`, `promo_lag_1`, `promo_lag_7`

---

## 🔧 Hiperparámetros del modelo

```python
params = {
    'objective': 'regression',
    'metric': 'rmse',
    'learning_rate': 0.1,
    'num_leaves': 64,
    'min_data_in_leaf': 200,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
}
```

**Conclusión sobre hiperparámetros**: bajar `learning_rate` a 0.03 mejora el RMSLE local ligeramente pero degradó el score en Kaggle. La config con `lr=0.1` es más robusta al test real.

---

## 📋 Próximos pasos

- [ ] Modelo recursivo de 16 días (propagar predicciones del día N al día N+1)
- [ ] Predictor separado para series con muchos ceros
- [ ] Ensemble con modelo lineal por familia (tendencia + estacionalidad)
- [ ] Feature: lag estacional de 364 días (mismo periodo del año anterior)

---

## 📚 Referencias

- [Kaggle Time Series Course](https://www.kaggle.com/learn/time-series)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- Competición original: [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
