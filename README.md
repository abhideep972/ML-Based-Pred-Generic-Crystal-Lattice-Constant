# Crystal Lattice Parameter Prediction using XGBoost

Predicting unit cell lattice parameters (a, b, c, α, β, γ) from chemical composition using XGBoost with 5-fold cross-validation, stratified by crystal system. Achieves 0.987 CV R² on cubic to 0.524 on monoclinic — with per-system strategy optimization grounded in crystallographic symmetry constraints.

## Scientific Motivation

### Why symmetry determines the strategy

A crystal's lattice parameters are not independent — they are coupled by symmetry constraints that reduce the effective degrees of freedom:

| Crystal System | Independent Params | Symmetry Constraints |
|----------------|:------------------:|---------------------|
| Cubic | a only | b = a, c = a, α = β = γ = 90° |
| Hexagonal | a, c | b = a, α = β = 90°, γ = 120° |
| Tetragonal | a, c | b = a, α = β = γ = 90° |
| Trigonal | a, c | α = β = γ ≠ 90°, tied to a/c |
| Orthorhombic | a, b, c | α = β = γ = 90° |
| Monoclinic | a, b, c, β | α = γ = 90° |
| Triclinic | a, b, c, α, β, γ | None |

**High-symmetry systems** (cubic through orthorhombic) have redundant or fixed angular parameters. Predicting all 6 targets jointly via multi-output trees leverages shared structure — a split that predicts a also helps predict b (because b = a in cubic, or b ∝ a in tetragonal). The 3 constant angles (90° or 120°) contribute zero noise.

**Low-symmetry systems** (monoclinic, triclinic) have uncorrelated targets. In monoclinic, β (the shear angle) has near-zero correlation with a, b, or c (ρ < 0.10). In triclinic, all 6 parameters are independent. Multi-output trees must compromise on split quality across uncorrelated targets — predicting 6 targets together yields worse performance on every single one than predicting 2 separately.

### Scientific basis for 2-target prediction

| Parameter | Physical origin | Predictable from composition? |
|-----------|-----------------|:-----------------------------:|
| a, b | In-plane bond lengths — ionic radii, electronegativity | **Yes** — direct function of atomic properties |
| c | Layer stacking — polytype-dependent | Partially — multiple polymorphs for same composition |
| α, β, γ | Bond angles — polyhedral tilting, packing geometry | **No** — structural choice, not chemical |

In triclinic and monoclinic, c and the angles represent **secondary structural degrees of freedom** — they are determined by how coordination polyhedra tilt and stack, not by atomic radii or bond strengths. Two materials with identical composition can crystallize with different c or β values (polymorphism). This variance is **irreducible from composition alone**.

By restricting to a and b (2-target), the model focuses on the compositionally-determinable information and avoids the noise from structurally-determined parameters.

## Methodology

### Pipeline Architecture

```
Raw Data (125K entries)
        │
        ▼
 Feature Engineering
   ├── Log-skew transform (MeltingT, AtomicWeight, etc.)
   ├── Chemistry aggregations (transition metals, alkali, halogens, avg period)
   ├── Near-zero-variance pruning (threshold = 0.001)
   ├── Rare element column removal
   └── Parquet cache for fast re-runs
        │
        ▼
 Per-System Modeling (7×)
   ├── System-specific target selection (6 or 2 targets)
   ├── Model strategy (shared multi-output or separate per target)
   ├── Hyperparameter tuning (HalvingRandomSearchCV for 3 systems)
   └── 5-fold cross-validation
        │
        ▼
 Evaluation + Visualization
   ├── Prediction vs truth scatter plots
   ├── Target distribution histograms
   ├── Residual analysis
   └── Results table + CSV export
```

### Per-System Strategy

| System | Strategy | Rationale |
|--------|----------|-----------|
| Cubic | 6-target shared, fast params (120 trees, max_bin=64) | 1 free param — all 6 targets are coupled. Score saturated at 0.987. |
| Hexagonal | 6-target shared, fast params | 2 free params, γ=120° is constant. Shared trees exploit a=b coupling. |
| Tetragonal | 6-target shared, fast params | 2 free params, all angles 90°. Same logic as hexagonal. |
| Trigonal | 6-target shared, tuned (HalvingSearch) | Angles vary with a/c ratio — shared structure still beneficial. Tuning needed for optimal splits. |
| Orthorhombic | 6-target shared, tuned | 3 free params, all angles 90°. Largest mid-symmetry system (21K samples). |
| Monoclinic | 2-target (a,b) separate models, tuned | α=γ=90° constants dropped. β uncorrelated with a,b. Separate models + tuned for 24K samples. |
| Triclinic | 2-target (a,b) separate models | 6 independent params. Shared trees hurt all targets. 2-target = clean a,b focus. |

### Target Scaling

Targets are standardized to zero mean unit variance for systems where scale imbalance dominates the loss (when one target's magnitude overwhelms others). Currently applied to monoclinic for balanced multi-target learning.

### Hyperparameter Tuning

Uses `HalvingRandomSearchCV` (factor=3, n_candidates=15, 2-fold inner CV) instead of exhaustive grid search — 16× faster by allocating more resources to promising parameter regions. Tuned systems (trigonal, orthorhombic, monoclinic) get 300 trees, max_bin=256; others use 120 trees, max_bin=64 with `num_parallel=4` for GPU-accelerated training.

Search space:
- n_estimators: [100, 200, 300, 400]
- max_depth: [3, 5, 7, 10]
- learning_rate: [0.01, 0.05, 0.1]
- subsample: [0.6, 0.8, 1.0]
- colsample_bytree: [0.6, 0.8, 1.0]
- reg_alpha: [0, 0.1, 1, 10]
- reg_lambda: [1, 2, 5, 10]

### GPU Acceleration

XGBoost uses `device="cuda"`, `tree_method="hist"`, `predictor="gpu_predictor"` for all models. The `num_parallel=4` parameter builds 4 trees simultaneously on GPU for fast (non-tuned) systems, providing ~3× speedup over sequential training.

## Results

### 5-Fold Cross-Validation

| System | n_samples | CV R² | CV R² Std | CV MAE | CV RMSE | Strategy |
|--------|:---------:|:-----:|:---------:|:-----:|:-------:|----------|
| Cubic | 14,656 | **0.987** | 0.004 | 0.086 | 0.236 | 6-target shared, fast |
| Hexagonal | 7,392 | **0.941** | 0.008 | 0.336 | 0.680 | 6-target shared, fast |
| Trigonal | 8,867 | **0.902** | 0.020 | 0.808 | 2.100 | 6-target shared, tuned |
| Tetragonal | 11,723 | **0.897** | 0.011 | 0.556 | 1.033 | 6-target shared, fast |
| Orthorhombic | 21,440 | **0.839** | 0.008 | 0.731 | 1.264 | 6-target shared, tuned |
| Triclinic | 12,237 | **0.750** | 0.009 | 0.694 | 1.047 | 2-target separate (a,b) |
| Monoclinic | 23,896 | **0.524** | 0.011 | 1.968 | 3.114 | 2-target separate + tuned (a,b) |

### Key Observations

1. **Cubic through orthorhombic (0.839–0.987)**: Multi-output trees exploit shared structure from symmetry constraints. Performance degrades smoothly with increasing degrees of freedom.

2. **Triclinic (0.750)**: 2-target (a,b) strategy recovers predictive power that was lost when forcing shared splits across 6 uncorrelated targets. Same composition → widely variable angles → angles are irreducible noise from the prediction perspective.

3. **Monoclinic (0.524)**: Remains the hardest system despite per-system optimization. The extreme range of a (1.3–82 Å) across 29,872 samples covering diverse chemistries from simple salts to framework minerals suggests near-irreducible error from composition alone.

### Honest vs Reported Scores

Multi-target R² with `uniform_average` includes constant targets (α=90°, γ=90° in monoclinic) as perfect predictions, inflating the reported average. The true performance on variable-only targets is lower for orthorhombic and monoclinic. Cubic, hexagonal, and tetragonal scores are essentially honest (angles are fixed at known constants).

## Project Structure

```
├── config.py                 # Configuration: paths, params, crystal systems
├── feature_engineering.py    # Log-skew, chemistry aggregations, pruning, parquet cache
├── train.py                  # XGBoost training, HalvingSearch tuning, cross-validation
├── evaluate.py               # Results table + CSV export
├── plot.py                   # Prediction vs truth scatter plots
├── plots_hist.py             # Histogram distribution plots
├── run.py                    # Main entry point
├── cache/
│   ├── tuning_params.json    # Cached hyperparameters
│   └── engineered_features.parquet  # Cached features
├── models/                   # Saved .pkl models (one per system)
├── results/
│   ├── results.csv           # Tabular results
│   └── results.txt           # Human-readable summary
├── plots/                    # Generated figures
├── Element_atom_no_stat+Enhanced_magpie.csv  # Dataset (~125K entries)
└── README.md                     # This file
```

## Usage

### Prerequisites

```
Python 3.8+
pandas, numpy, matplotlib, scikit-learn, xgboost, joblib
CUDA-capable GPU recommended (falls back to CPU)
```

### Running

```bash
python run.py
```

The pipeline:
1. Loads and preprocesses the dataset
2. Engineers features (log-skew transforms, chemistry aggregations) with Parquet caching
3. For each of 7 crystal systems: trains models with 5-fold CV, tunes hyperparameters where configured
4. Generates scatter plots + histogram distribution plots
5. Saves results table to CSV and models to .pkl files

### Outputs

| Output | Location | Description |
|--------|----------|-------------|
| Models | `models/*.pkl` | Trained XGBoost models per system |
| Results | `results/results.csv` | CV metrics, test scores, hyperparameters |
| Plots | `plots/` | Prediction vs truth + distribution histograms |

## References

- Ward et al., *Matminer: An open source toolkit for materials data mining*. Computational Materials Science (2018).
- Ward et al., *A general-purpose machine learning framework for predicting properties of inorganic materials*. npj Computational Materials (2016).
- Chen & Guestrin, *XGBoost: A Scalable Tree Boosting System*. KDD (2016).
- Jain et al., *The Materials Project: A materials genome approach to accelerating materials innovation*. APL Materials (2013).
