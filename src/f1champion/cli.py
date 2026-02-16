from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from .data import DatasetBuildConfig, build_historical_dataset, latest_season_features, save_dataset
from .model import evaluate, predict_champion, train_model


def _cmd_train(args: argparse.Namespace) -> int:
    config = DatasetBuildConfig(start_year=args.start_year, end_year=args.end_year)
    dataset = build_historical_dataset(config)
    save_dataset(dataset, args.dataset_out)

    training_result = train_model(dataset)
    print(evaluate(training_result))

    model_path = Path(args.model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as fh:
        pickle.dump(training_result.pipeline, fh)

    print(f"\nSaved dataset to {args.dataset_out}")
    print(f"Saved trained model to {args.model_out}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    config = DatasetBuildConfig(start_year=args.start_year, end_year=args.latest_year)
    dataset = build_historical_dataset(config)
    candidates = latest_season_features(dataset, args.latest_year)

    with Path(args.model_path).open("rb") as fh:
        model = pickle.load(fh)

    leaderboard = predict_champion(model, candidates)
    print("Predicted probability of winning the next F1 championship:\n")
    print(leaderboard[["driver_name", "constructor", "champion_probability"]].head(args.top_n).to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict the 2026 F1 champion using historical standings")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="fetch data and train a baseline model")
    train.add_argument("--start-year", type=int, default=2000)
    train.add_argument("--end-year", type=int, default=2025)
    train.add_argument("--dataset-out", default="data/historical_dataset.csv")
    train.add_argument("--model-out", default="artifacts/f1_champion_model.pkl")
    train.set_defaults(func=_cmd_train)

    predict = subparsers.add_parser("predict", help="predict championship probabilities")
    predict.add_argument("--model-path", default="artifacts/f1_champion_model.pkl")
    predict.add_argument("--start-year", type=int, default=2000)
    predict.add_argument("--latest-year", type=int, default=2025)
    predict.add_argument("--top-n", type=int, default=10)
    predict.set_defaults(func=_cmd_predict)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
