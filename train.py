import numpy as np
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import cross_validate, HalvingRandomSearchCV
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
import joblib

from config import (
    CV_FOLDS, RNG, TUNE_SYSTEMS, TUNE_PARAM_DIST, TUNE_CV,
    XGB_FAST_PARAMS, XGB_FULL_PARAMS, MODELS_DIR,
)


class ScaledTargetRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_params):
        self.base_params = base_params

    def fit(self, X, y):
        y_2d = np.asarray(y)
        self.scaler_ = StandardScaler()
        y_scaled = self.scaler_.fit_transform(y_2d)
        self.model_ = XGBRegressor(**self.base_params)
        self.model_.fit(X, y_scaled)
        return self

    def predict(self, X):
        return self.scaler_.inverse_transform(self.model_.predict(X))

    def score(self, X, y):
        return float(r2_score(y, self.predict(X)))


class MultiModelRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_params):
        self.base_params = base_params

    def fit(self, X, y):
        y_2d = np.asarray(y)
        self.models_ = [
            XGBRegressor(**self.base_params).fit(X, y_2d[:, i])
            for i in range(y_2d.shape[1])
        ]
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.models_])

    def score(self, X, y):
        return float(r2_score(y, self.predict(X)))


def _finalize_params(base, best_params):
    params = base.copy()
    for k, v in best_params.items():
        params[k] = v
    return {k: v for k, v in params.items() if k not in ("num_parallel",)}


def tune_model(X, y):
    base_params = {k: v for k, v in XGB_FULL_PARAMS.items()
                   if k not in ("multi_strategy", "num_parallel")}
    base_model = XGBRegressor(**base_params)

    search = HalvingRandomSearchCV(
        base_model,
        param_distributions=dict(TUNE_PARAM_DIST),
        n_candidates=15,
        factor=3,
        cv=TUNE_CV,
        scoring="r2",
        n_jobs=1,
        random_state=RNG,
        verbose=0,
        min_resources="smallest",
    )
    search.fit(X, y)
    return search.best_params_, search.best_score_


def _build_model(tuned, best_params, separate_targets, scale_targets=False):
    if tuned:
        params = _finalize_params(XGB_FULL_PARAMS, best_params)
    else:
        params = {k: v for k, v in XGB_FAST_PARAMS.items()}
    if separate_targets:
        return MultiModelRegressor(base_params=params)
    if scale_targets:
        return ScaledTargetRegressor(base_params=params)
    return XGBRegressor(**params)


def train_and_cv(system_name, X, y, cached_params=None, separate_targets=False, scale_targets=False):
    tuned = system_name in TUNE_SYSTEMS

    best_params = None
    if tuned:
        if cached_params:
            best_params = cached_params
        else:
            best_params, _ = tune_model(X, y)

    cv_model = _build_model(tuned, best_params, separate_targets, scale_targets)

    cv_results = cross_validate(
        cv_model, X, y,
        cv=CV_FOLDS,
        scoring={
            "r2": "r2",
            "neg_mae": "neg_mean_absolute_error",
            "neg_rmse": "neg_root_mean_squared_error",
        },
        n_jobs=1,
        return_train_score=True,
        error_score="raise",
    )

    model = _build_model(tuned, best_params, separate_targets, scale_targets)
    model.fit(X, y)

    joblib.dump(model, f"{MODELS_DIR}/{system_name}_best.pkl")

    summary = {
        "system": system_name,
        "n_samples": len(X),
        "n_features": X.shape[1],
        "train_r2": float(np.mean(cv_results["train_r2"])),
        "train_r2_std": float(np.std(cv_results["train_r2"], ddof=1)),
        "cv_r2": float(np.mean(cv_results["test_r2"])),
        "cv_r2_std": float(np.std(cv_results["test_r2"], ddof=1)),
        "cv_mae": float(-np.mean(cv_results["test_neg_mae"])),
        "cv_mae_std": float(np.std(cv_results["test_neg_mae"], ddof=1)),
        "cv_rmse": float(-np.mean(cv_results["test_neg_rmse"])),
        "cv_rmse_std": float(np.std(cv_results["test_neg_rmse"], ddof=1)),
        "model_path": f"{MODELS_DIR}/{system_name}_best.pkl",
    }

    if tuned and best_params:
        summary["best_params"] = best_params
    if separate_targets:
        summary["separate_targets"] = True
    if scale_targets:
        summary["target_scaled"] = True

    return model, summary
