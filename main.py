"""
main.py — Punto de entrada del pipeline completo.

Uso:
    python main.py                  # Pipeline completo (train + predict)
    python main.py --mode validate  # Solo validación local (single-fold)
    python main.py --mode multifold # Validación multi-fold
    python main.py --mode predict   # Solo predicción (requiere --model_path)
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, SUBMISSIONS_DIR, LGBM_PARAMS, VAL_START
from src.features import build_full_dataset, get_feature_cols
from src.model import (
    train_model, multifold_validation,
    feature_importance, predict_test, save_submission
)
from src.utils import rmsle


def load_data():
    """Carga todos los CSVs del directorio de datos."""
    print('Cargando datos...')
    t0 = time.time()

    train    = pd.read_csv(DATA_DIR / 'train.csv',          parse_dates=['date'])
    test     = pd.read_csv(DATA_DIR / 'test.csv',           parse_dates=['date'])
    stores   = pd.read_csv(DATA_DIR / 'stores.csv')
    oil      = pd.read_csv(DATA_DIR / 'oil.csv',            parse_dates=['date'])
    holidays = pd.read_csv(DATA_DIR / 'holidays_events.csv',parse_dates=['date'])

    print(f'  ok ({time.time()-t0:.1f}s) — '
          f'train: {len(train):,} filas, test: {len(test):,} filas')
    return train, test, stores, oil, holidays


def run_full(args):
    """Pipeline completo: construir features → entrenar → predecir."""
    train, test, stores, oil, holidays = load_data()

    print('\nConstruyendo dataset...')
    full = build_full_dataset(train, test, oil, stores, holidays)
    feature_cols = get_feature_cols(full)

    print(f'\nEntrenando modelo (val_start={VAL_START})...')
    model, score, best_iter, _ = train_model(
        full, feature_cols,
        val_start=VAL_START,
        params=LGBM_PARAMS,
        verbose=True
    )

    print('\nTop 15 features por importancia (gain):')
    imp = feature_importance(model, feature_cols, top_n=15)
    print(imp[['rank', 'feature', 'gain']].to_string(index=False))

    print('\nGenerando submission...')
    sub = predict_test(model, full, feature_cols, best_iter)
    sub_path = SUBMISSIONS_DIR / f'submission_lgbm_rmsle{score:.4f}.csv'
    save_submission(sub, sub_path)

    print(f'\n✓ RMSLE local: {score:.4f}')
    print(f'  Submission: {sub_path}')


def run_validate(args):
    """Solo validación local con single-fold."""
    train, test, stores, oil, holidays = load_data()

    print('\nConstruyendo dataset...')
    full = build_full_dataset(train, test, oil, stores, holidays)
    feature_cols = get_feature_cols(full)

    print(f'\nValidando (val_start={VAL_START})...')
    _, score, best_iter, val = train_model(
        full, feature_cols, verbose=True
    )
    print(f'\n✓ RMSLE local: {score:.4f}  (best_iter={best_iter})')


def run_multifold(args):
    """Validación multi-fold robusta."""
    train, test, stores, oil, holidays = load_data()

    print('\nConstruyendo dataset...')
    full = build_full_dataset(train, test, oil, stores, holidays)
    feature_cols = get_feature_cols(full)

    print('\nValidación multi-fold (folds de 2017 únicamente)...')
    print('NOTA: excluimos agosto-2016 (tiendas 18 y 25 cerradas ese periodo)\n')
    results, mean_s, std_s = multifold_validation(full, feature_cols, verbose=True)

    print(f'\n✓ RMSLE multi-fold: {mean_s:.4f} ± {std_s:.4f}')


# ── Entrypoint ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Store Sales Forecasting — Pipeline LightGBM'
    )
    parser.add_argument(
        '--mode',
        choices=['full', 'validate', 'multifold', 'predict'],
        default='full',
        help='Modo de ejecución (default: full)'
    )
    args = parser.parse_args()

    modes = {
        'full':      run_full,
        'validate':  run_validate,
        'multifold': run_multifold,
        'predict':   run_validate,  # placeholder, se puede extender
    }
    modes[args.mode](args)


if __name__ == '__main__':
    main()
