"""
utils.py — Funciones de utilidad compartidas.
"""
import numpy as np
import pandas as pd
import time
from functools import wraps


# ── Métrica ────────────────────────────────────────────────────────────────

def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Squared Logarithmic Error.
    Métrica oficial de la competición.

    Propiedades importantes:
    - Penaliza más subestimar que sobreestimar.
    - Maneja bien el rango asimétrico de ventas (0 a 124k).
    - El +1 dentro del log permite ventas = 0.
    - Equivalente a RMSE en escala log1p.
    """
    y_true = np.clip(np.asarray(y_true, dtype=np.float64), 0, None)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


# ── Timing ─────────────────────────────────────────────────────────────────

def timer(name: str = ''):
    """Decorador para medir el tiempo de ejecución de una función."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            label = name or func.__name__
            t0 = time.time()
            result = func(*args, **kwargs)
            print(f'  [{label}] {time.time() - t0:.1f}s')
            return result
        return wrapper
    return decorator


# ── Diagnóstico ────────────────────────────────────────────────────────────

def error_breakdown(val: pd.DataFrame, pred_col: str = 'pred', target_col: str = 'sales'):
    """
    Desglosa el RMSLE por día, familia y tienda.
    Útil para identificar qué falla en un fold.

    Returns: dict con DataFrames de error por agrupación.
    """
    val = val.copy()
    val['_sq_log_err'] = (np.log1p(val[pred_col].clip(0)) -
                          np.log1p(val[target_col].clip(0))) ** 2

    by_day = (val.groupby('date')['_sq_log_err']
                 .mean().apply(np.sqrt)
                 .reset_index(name='rmsle')
                 .sort_values('date'))

    by_family = (val.groupby('family', observed=True)['_sq_log_err']
                    .mean().apply(np.sqrt)
                    .reset_index(name='rmsle')
                    .sort_values('rmsle', ascending=False))

    by_store = (val.groupby('store_nbr', observed=True)['_sq_log_err']
                   .mean().apply(np.sqrt)
                   .reset_index(name='rmsle')
                   .sort_values('rmsle', ascending=False))

    # Sesgo: predecimos de más (+) o de menos (-)
    val['_log_diff'] = np.log1p(val[pred_col].clip(0)) - np.log1p(val[target_col].clip(0))
    bias = {
        'mean':     float(val['_log_diff'].mean()),
        'median':   float(val['_log_diff'].median()),
        'pct_over': float((val['_log_diff'] > 0).mean() * 100),
    }

    return {
        'by_day':    by_day,
        'by_family': by_family,
        'by_store':  by_store,
        'bias':      bias,
    }


def print_breakdown(breakdown: dict, top_n: int = 10):
    """Imprime el resultado de error_breakdown de forma legible."""
    print(f'\n--- Error por día ---')
    print(breakdown['by_day'].to_string(index=False))

    print(f'\n--- Top {top_n} familias con más error ---')
    print(breakdown['by_family'].head(top_n).to_string(index=False))

    print(f'\n--- Top {top_n} tiendas con más error ---')
    print(breakdown['by_store'].head(top_n).to_string(index=False))

    b = breakdown['bias']
    print(f'\n--- Sesgo ---')
    print(f'  Error medio  : {b["mean"]:+.4f}  (>0 = predecimos de más)')
    print(f'  Mediana      : {b["median"]:+.4f}')
    print(f'  % sobre-pred : {b["pct_over"]:.1f}%')


# ── Validación de submissions ──────────────────────────────────────────────

def validate_submission(sub: pd.DataFrame, expected_rows: int = 28512):
    """Comprueba que una submission tiene el formato correcto."""
    assert set(sub.columns) == {'id', 'sales'}, \
        f"Columnas esperadas: id, sales. Encontradas: {sub.columns.tolist()}"
    assert len(sub) == expected_rows, \
        f"Filas esperadas: {expected_rows}. Encontradas: {len(sub)}"
    assert (sub.sales >= 0).all(), \
        f"Hay {(sub.sales < 0).sum()} predicciones negativas"
    assert sub.sales.isnull().sum() == 0, \
        f"Hay {sub.sales.isnull().sum()} predicciones nulas"
    print(f'  Submission OK: {len(sub)} filas, '
          f'media={sub.sales.mean():.2f}, '
          f'max={sub.sales.max():.2f}')
