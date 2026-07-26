CRYSTAL_SYSTEMS = [
    ("cubic", 195, 230),
    ("hexagonal", 168, 194),
    ("trigonal", 143, 167),
    ("tetragonal", 75, 142),
    ("orthorhombic", 16, 74),
    ("monoclinic", 3, 15),
    ("triclinic", 1, 2),
]

TARGETS = ["a", "b", "c", "alpha", "beta", "gamma"]
SYSTEM_TARGETS = {
    "triclinic": ["a", "b"],
    "monoclinic": ["a", "b"],
}
LEAK_GEOM = ["v"]
IDS = ["mp_id", "formula", "full_formula"]

DROP_COLS = TARGETS + LEAK_GEOM + IDS

RNG = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

N_JOBS = 16
USE_GPU = True

GPU_PARAMS = {
    "device": "cuda",
    "tree_method": "hist",
    "predictor": "gpu_predictor",
}

XGB_FAST_PARAMS = {
    "n_estimators": 120,
    "learning_rate": 0.1,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RNG,
    "n_jobs": N_JOBS,
    "max_bin": 64,
    "multi_strategy": "multi_output_tree",
    "num_parallel": 4,
}

XGB_FULL_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.1,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RNG,
    "n_jobs": N_JOBS,
    "max_bin": 256,
    "multi_strategy": "multi_output_tree",
}

if USE_GPU:
    XGB_FAST_PARAMS.update(GPU_PARAMS)
    XGB_FULL_PARAMS.update(GPU_PARAMS)

TUNE_SYSTEMS = ["trigonal", "orthorhombic", "monoclinic"]
SEPARATE_SYSTEMS = ["triclinic", "monoclinic"]
TARGET_SCALE_SYSTEMS = []
TUNE_N_ITER = 20
TUNE_CV = 2
TUNE_PARAM_DIST = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [3, 5, 7, 10],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_alpha": [0, 0.1, 1, 10],
    "reg_lambda": [1, 2, 5, 10],
}

DATA_PATH = "Element_atom_no_stat+Enhanced_magpie.csv"
CACHE_DIR = "cache"
MODELS_DIR = "models"
RESULTS_DIR = "results"
PLOTS_DIR = "plots"
FEATURES_CACHE = f"{CACHE_DIR}/engineered_features.parquet"
TUNE_CACHE_PATH = f"{CACHE_DIR}/tuning_params.json"

ENGINEER_FEATURES = True
