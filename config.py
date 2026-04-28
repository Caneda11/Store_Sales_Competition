"""
config.py — Configuración central del proyecto.
Cambia DATA_DIR para apuntar a tu carpeta de datos.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / 'data'
SUBMISSIONS_DIR = ROOT_DIR / 'submissions'
SUBMISSIONS_DIR.mkdir(exist_ok=True)

# ── Fechas clave ───────────────────────────────────────────────────────────
TRAIN_START        = '2015-01-01'   # Recortamos a 2015 para reducir ruido y tiempo
EARTHQUAKE_START   = '2016-04-16'   # Terremoto de magnitud 7.8
EARTHQUAKE_END     = '2016-05-31'   # Fin del periodo de efecto principal
VAL_START          = '2017-07-31'   # Inicio de la ventana de validación local
HORIZON            = 16             # Días a predecir (igual que el test de Kaggle)

# ── Folds de validación multi-fold (solo 2017, sin agosto-2016 contaminado) ─
# Las tiendas 18 y 25 estuvieron cerradas ago-nov 2016, lo que hace
# que ese fold tenga un RMSLE artificialmente alto (~0.78) y no sea
# representativo del test real. Se excluye del multi-fold.
MULTIFOLD_STARTS = [
    '2017-07-31',
    '2017-07-15',
    '2017-06-29',
    '2017-06-13',
]

# ── Parámetros del modelo LightGBM ─────────────────────────────────────────
# Conclusión tras experimentación:
# - lr=0.1 es más robusto que lr=0.03 al test real (aunque 0.03 gana en local)
# - num_leaves=64, min_data_in_leaf=200 es el punto dulce para este dataset
# - El "retrain con todo el train" no mejora en esta competición
LGBM_PARAMS = {
    'objective':         'regression',
    'metric':            'rmse',        # rmse en escala log == rmsle en escala original
    'learning_rate':     0.1,
    'num_leaves':        64,
    'min_data_in_leaf':  200,
    'feature_fraction':  0.8,
    'bagging_fraction':  0.8,
    'bagging_freq':      5,
    'verbose':           -1,
    'n_jobs':            -1,
}
LGBM_NUM_ROUNDS    = 2000           # Máximo de iteraciones (early stopping detiene antes)
LGBM_EARLY_STOP    = 50             # Rondas sin mejora antes de parar
LGBM_LOG_EVERY     = 100            # Mostrar progreso cada N rondas

# ── Features ───────────────────────────────────────────────────────────────
# Columnas que NO son features (se excluyen al construir X)
NON_FEATURE_COLS = {'id', 'date', 'sales', '_part'}

# Columnas categóricas para LightGBM
CAT_COLS = ['store_nbr', 'family', 'city', 'state', 'type', 'cluster', 'dow', 'month']

# Lags de ventas (todos >= HORIZON para evitar leakage)
SALES_LAGS = [16, 30, 60]

# Ventanas para rolling mean (sobre serie shift-16)
SALES_ROLL_WINDOWS = [3, 7, 14, 28]

# Lags de onpromotion (sí disponible en test, puede ser < HORIZON)
PROMO_LAGS = [1, 7]

# ── Experimentos descartados ──────────────────────────────────────────────
# Las siguientes ideas se probaron y empeoraron el RMSLE. No eliminar —
# sirven como documentación para no repetirlos.
#
# ❌ sales_roll_56, sales_roll_112:
#    Canibalización: el modelo abandonó sales_roll_7/14 y empeoró +0.001.
#
# ❌ days_since_holiday, days_to_next_holiday:
#    No aportaron señal útil. RMSLE +0.0037.
#
# ❌ te_family_dow, te_store_family_dow (target encoding con todo el train):
#    El modelo "adoró" la feature (rank 4) pero el RMSLE empeoró +0.023.
#    Problema: la media histórica 2015-2017 está contaminada por la evolución
#    de la empresa. Si se prueba de nuevo, usar solo los últimos 90 días.
#
# ❌ lr=0.03, leaves=128, min_data=100 + retrain full:
#    Mejora local ligera (0.4068 vs 0.4089) pero Kaggle empeoró a 0.484.
#    Conclusión: lr=0.1 es más robusto al test real.
