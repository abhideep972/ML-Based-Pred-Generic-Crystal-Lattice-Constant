import sys
import os
import json
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    CRYSTAL_SYSTEMS, DROP_COLS, TARGETS, RNG, TEST_SIZE, DATA_PATH,
    ENGINEER_FEATURES, CACHE_DIR, TUNE_CACHE_PATH, TUNE_SYSTEMS,
    SEPARATE_SYSTEMS, SYSTEM_TARGETS, TARGET_SCALE_SYSTEMS,
)
from train import train_and_cv
from evaluate import score_model, build_results_table
from plot import plot_predictions
from plots_hist import plot_cv_r2_comparison

if ENGINEER_FEATURES:
    from feature_engineering import engineer_features


def main():
    print("=" * 60)
    print("  Crystal Lattice Parameter Prediction Pipeline")
    print("  Models: XGBoost 6-target | 5-fold CV")
    print("  GPU: Full utilization | CPU: 16 cores")
    print("  Optimizations: HalvingSearch, fast/full params, categoricals")
    print("=" * 60)

    print("\n  Loading data...")
    df = pd.read_csv(DATA_PATH)

    pos_cols = ["a", "b", "c"]
    for col in pos_cols:
        if col in df.columns:
            df = df[df[col] > 0]

    for col in ["alpha", "beta", "gamma"]:
        if col in df.columns:
            df = df[df[col] > 0]

    df = df.dropna().reset_index(drop=True)

    for col in df.select_dtypes(include=[np.int64]).columns:
        df[col] = df[col].astype(np.int32)

    tuning_cache = {}
    if os.path.exists(TUNE_CACHE_PATH):
        with open(TUNE_CACHE_PATH, "r") as f:
            tuning_cache = json.load(f)
        print(f"  Loaded tuning cache with {len(tuning_cache)} systems")

    if ENGINEER_FEATURES:
        fe_t0 = time.time()
        df = engineer_features(df)
        fe_t = time.time() - fe_t0
        m, s = divmod(int(fe_t), 60)
        print(f"  Feature engineering: {m}m {s}s")

    all_summaries = []
    timing_log = []

    pipeline_start = time.time()

    for sys_name, sg_low, sg_high in CRYSTAL_SYSTEMS:
        print(f"\n{'-'*60}")
        print(f"  Processing: {sys_name.upper()} (space groups {sg_low}-{sg_high})")
        print(f"{'-'*60}")

        t0 = time.time()

        sg_col = "space_group" if "space_group" in df.columns else None
        if sg_col:
            sub = df[
                (df[sg_col] >= sg_low) &
                (df[sg_col] <= sg_high)
            ].copy()
        else:
            sub = df.copy()

        if len(sub) < 20:
            print(f"  Skipped - only {len(sub)} samples")
            continue

        existing_cols = [c for c in DROP_COLS if c in sub.columns]
        X = sub.drop(columns=existing_cols)
        targets = SYSTEM_TARGETS.get(sys_name, TARGETS)
        y = sub[targets]

        print(f"  Samples: {len(X)} | Features: {X.shape[1]} | Targets: {y.shape[1]}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RNG,
        )

        cached = tuning_cache.get(sys_name) if sys_name in TUNE_SYSTEMS else None
        if cached:
            print(f"  Using cached params, skipping tuning")
        separate = sys_name in SEPARATE_SYSTEMS
        scale = sys_name in TARGET_SCALE_SYSTEMS
        model, summary = train_and_cv(sys_name, X_train, y_train,
                                       cached_params=cached,
                                       separate_targets=separate,
                                       scale_targets=scale)

        train_r2 = score_model(model, X_train, y_train)
        test_r2 = score_model(model, X_test, y_test)
        summary["test_r2"] = round(test_r2, 4)
        summary["train_r2_final"] = round(train_r2, 4)

        elapsed = time.time() - t0
        mins, secs = divmod(int(elapsed), 60)
        timing_log.append((sys_name, elapsed))

        print(f"  Train R2: {train_r2:.4f} | Test R2: {test_r2:.4f}")
        print(f"  CV R2:    {summary['cv_r2']:.4f} +/- {summary['cv_r2_std']:.4f}")
        print(f"  CV MAE:   {summary['cv_mae']:.4f} +/- {summary['cv_mae_std']:.4f}")
        print(f"  CV RMSE:  {summary['cv_rmse']:.4f} +/- {summary['cv_rmse_std']:.4f}")
        print(f"  Time:     {mins}m {secs}s")

        plot_predictions(sys_name, model, X_test, y_test, test_r2)

        all_summaries.append(summary)

        if sys_name in TUNE_SYSTEMS and "best_params" in summary:
            tuning_cache[sys_name] = summary["best_params"]

    total_elapsed = time.time() - pipeline_start

    if tuning_cache:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(TUNE_CACHE_PATH, "w") as f:
            json.dump(tuning_cache, f, indent=2)
        print(f"\n  Tuning cache saved to {TUNE_CACHE_PATH}")

    print(f"\n{'='*60}")
    print("  TIMING SUMMARY")
    print(f"{'='*60}")
    print(f"{'System':<15} {'Time':>10}")
    print("-" * 25)
    for name, secs in timing_log:
        m, s = divmod(int(secs), 60)
        print(f"{name:<15} {m:>2}m {s:>2}s")
    tot_m, tot_s = divmod(int(total_elapsed), 60)
    print("-" * 25)
    print(f"{'TOTAL':<15} {tot_m:>2}m {tot_s:>2}s")
    print("=" * 60)

    if all_summaries:
        build_results_table(all_summaries)

    plot_cv_r2_comparison(all_summaries)

    print(f"\n{'='*60}")
    print("  Pipeline complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
