"""
model.py — Entrenamiento, validación y predicción con LightGBM.

Conclusiones experimentales incorporadas:
    - Entrenamos sobre log1p(sales) con objetivo MSE, equivalente a RMSLE.
    - No hacemos "retrain con todo" — demostró degradar el score en Kaggle.
    - El multi-fold usa solo ventanas de 2017 (agosto-2016 está contaminado
      por cierres de tiendas 18 y 25).
    - lr=0.1 es más robusto que lr=0.03 al test real.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import time
from typing import Optional

from src.config import (
    LGBM_PARAMS, LGBM_NUM_ROUNDS, LGBM_EARLY_STOP, LGBM_LOG_EVERY,
    VAL_START, MULTIFOLD_STARTS, HORIZON, CAT_COLS
)
from src.features import get_feature_cols
from src.utils import rmsle


# ── Entrenamiento simple ───────────────────────────────────────────────────

def train_model(full: pd.DataFrame,
                feature_cols: list,
                val_start: str = VAL_START,
                params: Optional[dict] = None,
                num_rounds: int = LGBM_NUM_ROUNDS,
                early_stop: int = LGBM_EARLY_STOP,
                log_every: int = LGBM_LOG_EVERY,
                verbose: bool = True) -> tuple:
    """
    Entrena un modelo LightGBM con validación temporal.

    Estrategia:
        - Train: todos los datos hasta val_start.
        - Val:   HORIZON días desde val_start.
        - Early stopping sobre val para determinar el número óptimo de árboles.
        - NO reentrenamos con val — demostró degradar el score público.

    Returns:
        (model, score, best_iteration, val_df_con_predicciones)
    """
    if params is None:
        params = LGBM_PARAMS

    val_start_ts  = pd.Timestamp(val_start)
    val_end_ts    = val_start_ts + pd.Timedelta(days=HORIZON - 1)
    train_part    = full[full._part == 'train']

    tr  = train_part[train_part.date <  val_start_ts]
    val = train_part[(train_part.date >= val_start_ts) &
                     (train_part.date <= val_end_ts)].copy()

    X_tr  = tr[feature_cols]
    y_tr  = np.log1p(tr.sales.values.astype(np.float32))
    X_val = val[feature_cols]
    y_val = np.log1p(val.sales.values.astype(np.float32))

    dtr  = lgb.Dataset(X_tr, label=y_tr,
                       categorical_feature=CAT_COLS, free_raw_data=False)
    dval = lgb.Dataset(X_val, label=y_val,
                       categorical_feature=CAT_COLS,
                       reference=dtr, free_raw_data=False)

    log_level = log_every if verbose else 0
    t0 = time.time()
    model = lgb.train(
        params, dtr,
        num_boost_round=num_rounds,
        valid_sets=[dval],
        callbacks=[
            lgb.early_stopping(early_stop),
            lgb.log_evaluation(log_level)
        ]
    )
    elapsed = time.time() - t0

    val_pred = np.expm1(
        model.predict(X_val, num_iteration=model.best_iteration)
    ).clip(0)
    score = rmsle(val.sales.values, val_pred)
    val['pred'] = val_pred

    if verbose:
        print(f'\n>>> RMSLE local: {score:.4f}  '
              f'(best_iter={model.best_iteration}, t={elapsed:.1f}s, '
              f'features={len(feature_cols)})')

    return model, score, model.best_iteration, val


# ── Validación multi-fold ──────────────────────────────────────────────────

def multifold_validation(full: pd.DataFrame,
                          feature_cols: list,
                          fold_starts: Optional[list] = None,
                          params: Optional[dict] = None,
                          verbose: bool = True) -> tuple:
    """
    Validación sobre múltiples ventanas temporales de HORIZON días.

    Por qué multi-fold:
        Una sola ventana de validación puede ser atípica (festivos, eventos).
        El multi-fold da una estimación más robusta y detecta configuraciones
        que solo funcionan en una ventana (overfitting a la val).

    Por qué excluimos agosto-2016:
        Las tiendas 18 y 25 estuvieron cerradas durante ese periodo,
        lo que eleva el RMSLE a ~0.78 artificialmente. No es representativo
        del test real, donde ambas tiendas están operativas.

    Returns:
        (lista de (fecha, score, iter), media, std)
    """
    if fold_starts is None:
        fold_starts = [pd.Timestamp(d) for d in MULTIFOLD_STARTS]
    if params is None:
        params = LGBM_PARAMS

    train_part = full[full._part == 'train']
    results = []

    for start in fold_starts:
        end = start + pd.Timedelta(days=HORIZON - 1)
        tr  = train_part[train_part.date < start]
        val = train_part[(train_part.date >= start) &
                         (train_part.date <= end)]

        if len(val) == 0:
            print(f'  Fold {start.date()}: sin datos, saltando.')
            continue

        X_tr  = tr[feature_cols]
        y_tr  = np.log1p(tr.sales.values.astype(np.float32))
        X_val = val[feature_cols]
        y_val = np.log1p(val.sales.values.astype(np.float32))

        dtr  = lgb.Dataset(X_tr, label=y_tr,
                           categorical_feature=CAT_COLS, free_raw_data=False)
        dval = lgb.Dataset(X_val, label=y_val,
                           categorical_feature=CAT_COLS,
                           reference=dtr, free_raw_data=False)

        model = lgb.train(
            params, dtr, num_boost_round=LGBM_NUM_ROUNDS,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(LGBM_EARLY_STOP), lgb.log_evaluation(0)]
        )

        val_pred = np.expm1(
            model.predict(val[feature_cols], num_iteration=model.best_iteration)
        ).clip(0)
        score = rmsle(val.sales.values, val_pred)
        results.append((start.date(), score, model.best_iteration))

        if verbose:
            print(f'  Fold {start.date()} -> {end.date()}: '
                  f'RMSLE={score:.4f}, iter={model.best_iteration}')

    scores = [r[1] for r in results]
    mean_s = float(np.mean(scores))
    std_s  = float(np.std(scores))

    if verbose:
        print(f'\n  Media: {mean_s:.4f}  ±  std: {std_s:.4f}')

    return results, mean_s, std_s


# ── Feature importance ─────────────────────────────────────────────────────

def feature_importance(model: lgb.Booster,
                        feature_cols: list,
                        top_n: int = 20) -> pd.DataFrame:
    """Devuelve la importancia de features ordenada por gain."""
    imp = pd.DataFrame({
        'feature': feature_cols,
        'gain':    model.feature_importance(importance_type='gain'),
        'splits':  model.feature_importance(importance_type='split'),
    }).sort_values('gain', ascending=False).reset_index(drop=True)
    imp['rank'] = imp.index + 1
    return imp.head(top_n)


# ── Predicción y submission ────────────────────────────────────────────────

def predict_test(model: lgb.Booster,
                  full: pd.DataFrame,
                  feature_cols: list,
                  best_iteration: Optional[int] = None) -> pd.DataFrame:
    """
    Genera predicciones para el test y devuelve un DataFrame de submission.

    NOTA: No hacemos retrain con todo el train. Ver docs/experiment_log.md
    para el experimento que demostró que esto degrada el score en Kaggle.
    """
    test_part = full[full._part == 'test']
    X_test = test_part[feature_cols]

    iter_ = best_iteration or model.best_iteration
    preds = np.expm1(model.predict(X_test, num_iteration=iter_)).clip(0)

    sub = pd.DataFrame({
        'id':    test_part.id.values.astype(int),
        'sales': preds,
    }).sort_values('id').reset_index(drop=True)

    return sub


def save_submission(sub: pd.DataFrame, path: str, verbose: bool = True):
    """Guarda la submission y muestra estadísticas básicas."""
    from src.utils import validate_submission
    validate_submission(sub)
    sub.to_csv(path, index=False)
    if verbose:
        print(f'  Submission guardada en: {path}')
