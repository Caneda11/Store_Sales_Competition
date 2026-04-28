"""
features.py — Todo el feature engineering del proyecto.

Diseño:
    1. build_base_features()  — Calendario, oil, stores, festivos.
    2. add_lag_features()     — Lags y rolling de sales y onpromotion.
    3. build_full_dataset()   — Orquesta los dos pasos anteriores sobre
                                el dataframe combinado train+test.

Regla de oro sobre lags:
    El horizonte de predicción es 16 días. Cualquier lag de 'sales'
    debe ser >= 16 para no usar ventas del propio test (data leakage).
    'onpromotion' sí está disponible en el test, por lo que sus lags
    pueden ser < 16.

Experimentos descartados (ver config.py para detalles):
    - Rolling largos (56, 112 días): canibalización.
    - Distancia a festivos: sin señal útil.
    - Target encoding con todo el train: overfitting a la media histórica.
"""
import numpy as np
import pandas as pd
from src.config import (
    TRAIN_START, EARTHQUAKE_START, EARTHQUAKE_END,
    SALES_LAGS, SALES_ROLL_WINDOWS, PROMO_LAGS,
    CAT_COLS, NON_FEATURE_COLS
)


def build_base_features(df: pd.DataFrame,
                         oil: pd.DataFrame,
                         stores: pd.DataFrame,
                         holidays: pd.DataFrame) -> pd.DataFrame:
    """
    Añade features de calendario, oil, metadatos de tienda y festivos.

    Args:
        df:       DataFrame combinado (train + test) con columnas básicas.
        oil:      DataFrame de precios del petróleo.
        stores:   DataFrame de metadatos de tiendas.
        holidays: DataFrame de festivos y eventos.

    Returns:
        DataFrame enriquecido.
    """
    df = df.copy()

    # ── Calendario ──────────────────────────────────────────────────────────
    df['dow']        = df.date.dt.dayofweek           # 0=lunes, 6=domingo
    df['day']        = df.date.dt.day                  # 1..31
    df['month']      = df.date.dt.month                # 1..12
    df['year']       = df.date.dt.year
    df['week']       = df.date.dt.isocalendar().week.astype(int)
    df['is_weekend'] = (df.dow >= 5).astype(np.int8)

    # Días de pago: sector público cobra el 15 y el último día del mes.
    # Las ventas de supermercados suben esos días y los siguientes.
    df['is_payday'] = (
        (df.day == 15) | (df.date == df.date + pd.offsets.MonthEnd(0))
    ).astype(np.int8)

    # Terremoto del 16 abril 2016: donaciones masivas durante semanas.
    # Feature binaria que marca el periodo de efecto.
    df['earthquake'] = (
        (df.date >= EARTHQUAKE_START) & (df.date <= EARTHQUAKE_END)
    ).astype(np.int8)

    # ── Petróleo ────────────────────────────────────────────────────────────
    # El petróleo no cotiza fines de semana → reindexar y rellenar con ffill.
    oil_idx  = pd.date_range(oil.date.min(), df.date.max(), freq='D')
    oil_full = (oil.set_index('date')
                   .reindex(oil_idx)
                   .rename_axis('date')
                   .reset_index())
    oil_full['dcoilwtico'] = oil_full['dcoilwtico'].ffill().bfill()
    oil_full['oil_ma_28']  = oil_full['dcoilwtico'].rolling(28, min_periods=1).mean()
    df = df.merge(oil_full, on='date', how='left')

    # ── Metadatos de tienda ──────────────────────────────────────────────────
    cols_needed = {'city', 'state', 'type', 'cluster'}
    if not cols_needed.issubset(df.columns):
        df = df.merge(stores, on='store_nbr', how='left')

    # ── Festivos ─────────────────────────────────────────────────────────────
    # IMPORTANTE: filtrar transferred=True.
    # Un festivo "transferred" no es festivo real ese día — fue movido
    # oficialmente a otra fecha. Incluirlo haría que el modelo aprenda
    # patrones incorrectos.
    h = holidays[~holidays.transferred].copy()

    # Limpiar columnas previas (seguridad ante re-ejecuciones)
    for col in ['is_nat_hol', 'is_reg_hol', 'is_loc_hol', 'is_holiday']:
        if col in df.columns:
            df = df.drop(columns=col)

    # Nacional: aplica a todas las tiendas del país.
    nat = (h[h.locale == 'National'][['date']]
            .drop_duplicates()
            .assign(is_nat_hol=1))
    df = df.merge(nat, on='date', how='left')
    df['is_nat_hol'] = df['is_nat_hol'].fillna(0).astype(np.int8)

    # Regional: aplica solo al estado cuyo nombre coincide con locale_name.
    reg = (h[h.locale == 'Regional'][['date', 'locale_name']]
            .rename(columns={'locale_name': 'state'})
            .drop_duplicates()
            .assign(is_reg_hol=1))
    df = df.merge(reg, on=['date', 'state'], how='left')
    df['is_reg_hol'] = df['is_reg_hol'].fillna(0).astype(np.int8)

    # Local: aplica solo a la ciudad cuyo nombre coincide con locale_name.
    loc = (h[h.locale == 'Local'][['date', 'locale_name']]
            .rename(columns={'locale_name': 'city'})
            .drop_duplicates()
            .assign(is_loc_hol=1))
    df = df.merge(loc, on=['date', 'city'], how='left')
    df['is_loc_hol'] = df['is_loc_hol'].fillna(0).astype(np.int8)

    df['is_holiday'] = (
        (df.is_nat_hol + df.is_reg_hol + df.is_loc_hol) > 0
    ).astype(np.int8)

    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Añade lags y rolling means de sales y onpromotion.

    CRÍTICO: El df debe estar ordenado por (store_nbr, family, date) y
    debe contener TANTO el train COMO el test. Solo así los lags del
    test se calculan correctamente desde el final del train.

    Lags de sales >= 16 días (horizonte del test) para evitar leakage.
    Lags de onpromotion pueden ser < 16 porque está disponible en el test.
    """
    df = df.sort_values(['store_nbr', 'family', 'date']).reset_index(drop=True)

    # ── Lags de ventas ───────────────────────────────────────────────────────
    g_sales = df.groupby(['store_nbr', 'family'])['sales']

    for lag in SALES_LAGS:
        df[f'sales_lag_{lag}'] = g_sales.shift(lag).astype(np.float32)

    # Rolling sobre la serie ya desplazada 16 días (evita leakage en todos
    # los días del horizonte, no solo el primero).
    df['_s16'] = g_sales.shift(16)
    for w in SALES_ROLL_WINDOWS:
        df[f'sales_roll_{w}'] = (
            df.groupby(['store_nbr', 'family'])['_s16']
              .transform(lambda s: s.rolling(w, min_periods=1).mean())
              .astype(np.float32)
        )
    df = df.drop(columns=['_s16'])

    # ── Lags de onpromotion ──────────────────────────────────────────────────
    # onpromotion está disponible en el test, así que podemos usar lags cortos.
    g_promo = df.groupby(['store_nbr', 'family'])['onpromotion']
    for lag in PROMO_LAGS:
        df[f'promo_lag_{lag}'] = g_promo.shift(lag).astype(np.float32)

    return df


def prepare_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte columnas categóricas al tipo correcto para LightGBM."""
    for col in CAT_COLS:
        if col in df.columns:
            df[col] = df[col].astype('category')
    return df


def get_feature_cols(df: pd.DataFrame) -> list:
    """Devuelve la lista de columnas usadas como features."""
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def build_full_dataset(train: pd.DataFrame,
                        test: pd.DataFrame,
                        oil: pd.DataFrame,
                        stores: pd.DataFrame,
                        holidays: pd.DataFrame,
                        train_start: str = TRAIN_START) -> pd.DataFrame:
    """
    Orquesta la construcción del dataset completo.

    Args:
        train:       DataFrame de train.csv.
        test:        DataFrame de test.csv.
        oil:         DataFrame de oil.csv.
        stores:      DataFrame de stores.csv.
        holidays:    DataFrame de holidays_events.csv.
        train_start: Fecha desde la que incluir datos de train.

    Returns:
        DataFrame combinado con todas las features, listo para dividir
        en (train_part, val, test_part) por la columna '_part'.
    """
    import time

    # Recortar train a partir de train_start
    train_recent = train[train.date >= train_start].copy()
    train_recent['sales'] = train_recent['sales'].astype(np.float32)

    # Añadir columna sales vacía al test para poder concatenar
    test_prep = test.copy()
    test_prep['sales'] = np.nan

    # Concatenar y ordenar
    full = pd.concat([
        train_recent.assign(_part='train'),
        test_prep.assign(_part='test')
    ], ignore_index=True)
    full = full.sort_values(['store_nbr', 'family', 'date']).reset_index(drop=True)

    print(f'  Dataset combinado: {len(full):,} filas '
          f'(train={len(train_recent):,}, test={len(test_prep):,})')

    # Paso 1: features básicas
    t0 = time.time()
    full = build_base_features(full, oil, stores, holidays)
    print(f'  Features básicas: {time.time()-t0:.1f}s')

    # Paso 2: lags y rolling
    t0 = time.time()
    full = add_lag_features(full)
    print(f'  Lags y rolling: {time.time()-t0:.1f}s')

    # Paso 3: categóricas
    full = prepare_categoricals(full)

    feature_cols = get_feature_cols(full)
    print(f'  Features totales: {len(feature_cols)}')

    return full
