"""CLI for the churn predictor.

Usage:
    python main.py train [--n 1000] [--seed 42] [--data data/churn_synthetic.csv]
    python main.py predict --tenure 12 --charges 85.0 --tickets 3 --usage 10.0 \
        --contract month-to-month --payment credit-card --internet fiber
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from churn_predictor.diagram import draw_architecture_diagram  # noqa: E402
from churn_predictor.generate_data import (  # noqa: E402
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    generate_churn_data,
)
from churn_predictor.model import (  # noqa: E402
    best_model_name,
    load_model,
    plot_confusion_matrix,
    plot_model_comparison,
    save_model,
    train_and_evaluate,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "churn_synthetic.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
CM_PATH = PROJECT_ROOT / "docs" / "confusion_matrix.svg"
COMPARISON_PATH = PROJECT_ROOT / "docs" / "model_comparison.svg"
ARCH_PATH = PROJECT_ROOT / "docs" / "architecture.svg"


def cmd_train(args: argparse.Namespace) -> int:
    """Generate data, train both models, evaluate, save artefacts."""
    df = generate_churn_data(n_customers=args.n, random_state=args.seed)
    df.to_csv(DATA_PATH, index=False)
    print(f"Generated {len(df)} synthetic customers -> {DATA_PATH}")
    print(f"Churn rate: {df['churn'].mean():.3f}")

    models, results, split = train_and_evaluate(df)

    print("\nModel comparison (test set, n=%d):" % len(split["y_test"]))
    header = f"{'model':<22}" + "".join(f"{m:>10}" for m in
                                        ["accuracy", "precision", "recall", "f1", "roc_auc"])
    print(header)
    for name, metrics in results.items():
        row = f"{name:<22}" + "".join(f"{metrics[m]:>10.4f}" for m in
                                      ["accuracy", "precision", "recall", "f1", "roc_auc"])
        print(row)

    best = best_model_name(results)
    print(f"\nBest model (by F1): {best}")
    save_model(models[best], MODEL_PATH)
    print(f"Saved best model -> {MODEL_PATH}")

    plot_confusion_matrix(
        models[best], split["X_test"], split["y_test"], CM_PATH,
        title=f"Confusion Matrix — {best.replace('_', ' ').title()}",
    )
    print(f"Saved confusion matrix -> {CM_PATH}")
    plot_model_comparison(results, models, split["X_test"], split["y_test"], COMPARISON_PATH)
    print(f"Saved model comparison -> {COMPARISON_PATH}")
    draw_architecture_diagram(ARCH_PATH)
    print(f"Saved architecture diagram -> {ARCH_PATH}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """Predict churn for a single customer from CLI arguments."""
    if not MODEL_PATH.exists():
        print(f"No trained model found at {MODEL_PATH}. Run 'python main.py train' first.")
        return 1

    row = {
        "tenure_months": args.tenure,
        "monthly_charges": args.charges,
        "support_tickets": args.tickets,
        "usage_hours_per_week": args.usage,
        "contract_type": args.contract,
        "payment_method": args.payment,
        "internet_service": args.internet,
    }
    X = pd.DataFrame([row])
    model = load_model(MODEL_PATH)
    pred = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0, 1])
    print(json.dumps(
        {"churn_prediction": pred, "churn_probability": round(proba, 4),
         "label": "churn" if pred == 1 else "stay"},
        indent=2,
    ))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Customer churn predictor (synthetic data).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Generate data, train and evaluate models.")
    p_train.add_argument("--n", type=int, default=1000, help="Number of synthetic customers.")
    p_train.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_train.set_defaults(func=cmd_train)

    p_pred = sub.add_parser("predict", help="Predict churn for one customer.")
    p_pred.add_argument("--tenure", type=float, required=True, help="Tenure in months.")
    p_pred.add_argument("--charges", type=float, required=True, help="Monthly charges ($).")
    p_pred.add_argument("--tickets", type=float, required=True, help="Support tickets opened.")
    p_pred.add_argument("--usage", type=float, required=True, help="Usage hours per week.")
    p_pred.add_argument("--contract", default="month-to-month",
                        choices=["month-to-month", "one-year", "two-year"])
    p_pred.add_argument("--payment", default="credit-card",
                        choices=["credit-card", "bank-transfer", "electronic-check"])
    p_pred.add_argument("--internet", default="fiber", choices=["fiber", "dsl", "none"])
    p_pred.set_defaults(func=cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
