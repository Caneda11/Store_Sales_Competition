# Registro de Experimentos

Cada experimento documentado con hipótesis, resultado y conclusión.
Formato: **Hipótesis → Resultado → Decisión**.

---

## Experimento 0 — Baseline: media móvil por (tienda, familia, dow)

**Fecha**: sesión inicial  
**Hipótesis**: La media de las últimas 8 semanas por (store, family, día de la semana) es un predictor razonable.  
**Implementación**: `groupby(['store_nbr','family','dow'])['sales'].mean()` sobre los últimos 56 días del train.  
**Resultado**:
- RMSLE local: 0.5209
- RMSLE Kaggle público: **0.4446**

**Conclusión**: ✅ Submission válida, pipeline funciona end-to-end. Mejor punto de referencia.

**Nota importante**: El local (0.52) fue PEOR que el público (0.44). Indica que la ventana de validación local (jul-ago 2017) es más difícil que el test de Kaggle (ago 2017). Esta asimetría se investiga en Experimento 6.

---

## Experimento 1 — LightGBM v1 con feature engineering básico

**Fecha**: segunda sesión  
**Hipótesis**: LightGBM con features de calendario, oil, festivos y lags supera al baseline.  
**Features** (29 total):
- Calendario: dow, day, month, year, week, is_weekend, is_payday, earthquake
- Oil: dcoilwtico, oil_ma_28
- Stores: store_nbr, city, state, type, cluster
- Holidays: is_nat_hol, is_reg_hol, is_loc_hol, is_holiday
- Lags sales: lag_16, lag_30, lag_60
- Rolling sales (sobre shift-16): roll_3, roll_7, roll_14, roll_28
- Promo lags: promo_lag_1, promo_lag_7

**Parámetros**: lr=0.1, num_leaves=64, min_data_in_leaf=200  
**Resultado**:
- RMSLE local: **0.4117** → mejora del 21% sobre baseline
- RMSLE Kaggle: no se subió en ese momento

**Conclusión**: ✅ Feature engineering sólido. Los rolling de ventas concentran casi toda la importancia del modelo (sales_roll_7: gain 3.3e+07 vs onpromotion: 3.9e+05).

---

## Experimento 2 — Rolling largos (56, 112 días)

**Hipótesis**: Rolling más largos capturan tendencia más estable y complementan a los cortos.  
**Resultado**:
- Local: 0.4220 (+0.010 vs v1 → PEOR)
- Kaggle: 0.4775

**Análisis**: El modelo abandonó sales_roll_7/14 y usó sales_roll_56 como splits principales. Los rolling cortos eran mejores predictores. **Canibalización de features**.

**Conclusión**: ❌ Descartado. Rolling largos > 28 días no ayudan en este problema.

---

## Experimento 3 — sales_roll_3 (rolling muy corto)

**Hipótesis**: Un rolling de 3 días captura tendencia muy reciente de forma complementaria a roll_7.  
**Resultado**: Local: 0.4109 (delta -0.0008 → ligera mejora)  
**Feature importance**: sales_roll_3 entra en el top 10.

**Conclusión**: ✅ Aceptado. Pasa a ser parte de las features permanentes.

---

## Experimento 4 — Distancia a festivos nacionales (days_since_holiday, days_to_next_holiday)

**Hipótesis**: Los días previos a festivos aumentan las ventas (compra anticipada). Un valor continuo es más informativo que el flag binario.  
**Resultado**: Local: 0.4146 (delta +0.0037 → PEOR)  
**Feature importance**: rank 15 y 19 con gains muy bajos.

**Análisis**: Las features de distancia redistribuyeron la importancia de sales_roll_7/14, creando ruido.

**Conclusión**: ❌ Descartado.

---

## Experimento 5 — Target encoding por (family, dow) y (store, family, dow)

**Hipótesis**: La media histórica por (familia, dow) o (tienda, familia, dow) captura interacciones que LightGBM no aprende bien con categóricas separadas.  
**Resultado**: Local: 0.4344 (delta +0.0235 → MUY PEOR). El modelo usó te_store_family_dow como rank 4 pero el RMSLE empeoró.

**Análisis**: La media fue calculada sobre 2015-2017. Los patrones de Favorita cambiaron mucho en ese periodo (tiendas nuevas, terremoto, crecimiento de ventas). La media histórica está contaminada y causa overfitting estructural. El modelo entrenó solo 116 iteraciones (early stopping muy pronto), síntoma claro.

**Próxima iteración si se prueba**: calcular el target encoding solo con los últimos 90 días, no con todo el histórico.

**Conclusión**: ❌ Descartado. No usar target encoding con ventana larga.

---

## Experimento 6 — Comparativa de hiperparámetros (lr y num_leaves)

**Hipótesis**: Bajar el learning rate y aumentar capacidad mejora el modelo.

| Config | RMSLE local | Iters | t(s) |
|---|---|---|---|
| lr=0.1, leaves=64 (base) | 0.4089 | 475 | 13.8 |
| lr=0.05, leaves=64 | 0.4135 | 723 | 20.6 |
| lr=0.05, leaves=128 | 0.4148 | 485 | 21.5 |
| lr=0.03, leaves=128 | 0.4139 | 635 | 28.2 |
| **lr=0.03, leaves=128, min_data=100** | **0.4068** | 637 | 28.1 |
| lr=0.03, leaves=256, min_data=100 | 0.4097 | 425 | 30.1 |

**Ganador local**: lr=0.03, leaves=128, min_data=100 (RMSLE 0.4068).  
**Resultado Kaggle con esta config**: 0.4843 → ¡empeoró!

**Conclusión**: ❌ lr=0.03 mejora el local pero degrada el Kaggle. La razón probable: más iteraciones con lr bajo sobreajustan a la ventana de validación. **Regla establecida: usar lr=0.1 para este problema**.

---

## Experimento 7 — Retrain con todo el train vs solo con tr

**Hipótesis**: Reentrenar con todo el train (incluyendo val) y best_iter*1.1 aprovecha los datos más recientes.

**Comparativa de predicciones**:
- Pred A (sin retrain): media=442.83, mediana=26.54, max=14365
- Pred B (retrain todo): media=438.63, mediana=26.48, max=14479
- Diferencia media absoluta: **19.98** (prácticamente idénticas)

**Conclusión**: ⚠️ El retrain con todo NO cambia las predicciones de forma significativa. El problema de degradación en Kaggle (v3 → 0.484) era el lr=0.03, no el retrain. **Regla establecida: mantener lr=0.1, sin retrain**.

---

## Experimento 8 — Multi-fold: descubrimiento del fold contaminado

**Hallazgo**: El fold agosto-2016 (RMSLE: 0.7776) estaba destruyendo la media del multi-fold.

**Causa**: Las tiendas 18 y 25 estuvieron **cerradas** durante agosto-noviembre 2016:
- Tienda 18: solo 254 días con ventas en 2016 (de 365). Brecha visible en el gráfico.
- Tienda 25: solo 299 días con ventas en 2016 (de 365). Misma situación.
- El modelo predice ventas "normales" porque ve historia pre-cierre, pero la realidad era cero.

**Impacto**: La media multi-fold con fold-2016 era 0.4929 (std 0.1645). Sin él: **0.3960 (std 0.0085)**.

**Conclusión**: ✅ Excluir agosto-2016 del multi-fold. Los folds de 2017 son estables y representativos.

---

## Estado actual

| Métrica | Valor |
|---|---|
| RMSLE local (single-fold, jul-31) | 0.4089 |
| RMSLE multi-fold limpio (4 folds 2017) | **0.3960 ± 0.0085** |
| Mejor score Kaggle público | **0.4446** (baseline media móvil) |

**Brecha local vs Kaggle**: ~0.04. Causas identificadas: agosto tiene patrones de inicio de año escolar y festivos regionales que el modelo solo ha visto una vez en el train.

---

## Próximos pasos propuestos

1. **Modelo recursivo de 16 días**: propagar predicciones del día N como input del día N+1. Debería reducir la degradación en el horizonte largo.
2. **Lag estacional (364 días)**: capturar patrón de Navidad anterior, Semana Santa anterior.
3. **Target encoding con ventana corta (90 días)**: re-intentar Experimento 5 con datos recientes.
4. **Predictor separado para series con muchos ceros**: el 31% de filas tiene sales=0. Un modelo de clasificación "¿vende o no?" + un modelo de regresión solo para ventas > 0 podría mejorar esas series.
5. **Ensemble con modelo lineal**: componente determinista de tendencia + estacionalidad, con LightGBM modelando los residuales.
