import yaml, argparse, pandas as pd


def main():
    parser = argparse.ArgumentParser("Run the pipeline")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as file:
        cfg = yaml.safe_load(file) # loads yaml into a dictionary cfg

    df = pd.read_parquet(cfg["input"]) # .head(n) for faster processing


    #out, log = Pipeline(cfg).run(df)
    #out.to_parquet(cfg["output"], index=False)
    #log.to_csv(cfg["output"].replace(".parquet", "_log.csv"), index=False)
    #print(log)

if __name__ == "__main__":
    main()