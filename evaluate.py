import pandas as pd

from config import RESULTS_DIR


def score_model(model, X, y):
    return model.score(X, y)


def build_results_table(all_summaries):
    df = pd.DataFrame(all_summaries)
    df = df.sort_values("cv_r2", ascending=False).reset_index(drop=True)

    print("")
    print("=" * 100)
    header = f"{'System':<15} {'n':>7} {'Feat':>5} {'Train R2':>10} {'CV R2':>8} {'CV-std':>7} "
    header += f"{'MAE':>8} {'MAE-std':>8} {'RMSE':>8} {'RMSE-std':>8}"
    print(header)
    print("-" * 100)

    for _, row in df.iterrows():
        print(
            f"{row['system']:<15} {row['n_samples']:>7} {row['n_features']:>5} "
            f"{row['train_r2']:>10.4f} {row['cv_r2']:>8.4f} {row['cv_r2_std']:>7.4f} "
            f"{row['cv_mae']:>8.4f} {row['cv_mae_std']:>8.4f} "
            f"{row['cv_rmse']:>8.4f} {row['cv_rmse_std']:>8.4f}"
        )

    print("-" * 100)
    print(f"{'Average':<15} {df['n_samples'].mean():>7.0f} {df['n_features'].mean():>5.1f} "
          f"{df['train_r2'].mean():>10.4f} {df['cv_r2'].mean():>8.4f} "
          f"{'':>7} {df['cv_mae'].mean():>8.4f} {'':>8} {df['cv_rmse'].mean():>8.4f}")
    print("=" * 100)

    csv_path = f"{RESULTS_DIR}/results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    txt_path = f"{RESULTS_DIR}/results.txt"
    with open(txt_path, "w") as f:
        f.write(df.to_string(index=False))
    print(f"Summary saved to {txt_path}")

    return df
