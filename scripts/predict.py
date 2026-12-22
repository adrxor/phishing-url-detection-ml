from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import joblib
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Predict phishing labels from engineered PhiUSIIL features.")
    parser.add_argument("--model", type=Path, required=True, help="Path to a saved .joblib model artifact.")
    parser.add_argument("--input", type=Path, required=True, help="CSV containing the required engineered features.")
    parser.add_argument("--output", type=Path, default=Path("results/new_predictions.csv"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    artifact = joblib.load(args.model)
    features = artifact["features"]
    frame = pd.read_csv(args.input, low_memory=False)
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise ValueError(f"Input CSV is missing required feature columns: {missing}")

    pipeline = artifact["pipeline"]
    prediction = pipeline.predict(frame[features])
    output = pd.DataFrame({"predicted_class": prediction})
    output["predicted_label"] = output["predicted_class"].map({1: "phishing", 0: "legitimate"})
    if hasattr(pipeline, "predict_proba"):
        output["phishing_probability"] = pipeline.predict_proba(frame[features])[:, 1]
    elif hasattr(pipeline, "decision_function"):
        output["decision_score"] = pipeline.decision_function(frame[features])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Predictions written to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
