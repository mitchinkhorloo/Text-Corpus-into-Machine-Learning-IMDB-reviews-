import yaml, pandas as pd
from argparse import ArgumentParser
from pathlib import Path
from src.pipeline import Pipeline
from src.evaluate import evaluate

SEEDS = [0, 1, 2]
# runs pipeline.run, and evaluate for every single config in a commandline given folder, or configs for default
def main():
    parser = ArgumentParser(description="Run all configs in folder and evaluate each")
    parser.add_argument("--config_folder", default="configs")
    parser.add_argument("--sample", type=int, help="Use N random rows for faster tests") # for a single config

    args = parser.parse_args()

    Path("data/processed/logs").mkdir(parents=True, exist_ok=True)

    cfg_paths = sorted(Path(args.config_folder).glob("*.yaml"))

    initial_cfg = yaml.safe_load(cfg_paths[0].open())
    initial_df = pd.read_parquet(initial_cfg["input"]).fillna("")
    if args.sample:
        initial_df = initial_df.sample(args.sample, random_state=0).reset_index(drop=True)
    rows = []

    # add the raw data first, aka initial df
    for seed in SEEDS:
        raw_result = evaluate(initial_df, text_col=initial_cfg["text_col"], label_col=initial_cfg["label_col"], seed=seed)
        rows.append({"config": "config_raw", "seed": seed, "n_docs": len(initial_df), **raw_result})

    for path in cfg_paths:
        name = path.stem
        cfg = yaml.safe_load(path.open())
        print(f"__________Doing_{name}_config__________")
        df, log = Pipeline(cfg).run(initial_df)

        log.to_csv(f"data/processed/logs/{name}_log.csv", index=False)
        for seed in SEEDS:
            result = evaluate(df, text_col="text_processed", label_col=cfg["label_col"], seed=seed)
            rows.append({"config": name, "seed": seed, "n_docs": len(df), **result})

    ablation_study = pd.DataFrame(rows)
    ablation_study.to_csv("data/processed/ablation_results.csv", index=False)

    summary = (ablation_study.groupby("config")
               .agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"),
                    acc_mean=("accuracy", "mean"),
                    vocab=("vocab_size", "mean"), docs=("n_docs", "mean"))
               .sort_values("f1_mean", ascending=False))
    print("\n", summary.round(4))


if __name__ == "__main__":
    main()


