"""Evaluate outputs/results.csv against a ground-truth labels CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def evaluate(results_path: str | Path, labels_path: str | Path, threshold: float | None = None) -> None:
    results = {row["clip_id"]: row for row in load_csv(results_path)}
    labels = load_csv(labels_path)

    tp = fp = tn = fn = 0
    missing = []
    errors = []

    for row in labels:
        clip_id = row["clip_id"].strip()
        truth = int(row["label"])  # 1 = theft/concealment, 0 = normal

        if clip_id not in results:
            missing.append(clip_id)
            continue

        res = results[clip_id]
        if threshold is not None:
            pred = 1 if float(res["fused_score"]) >= threshold else 0
        else:
            pred = int(res["prediction"])

        if truth == 1 and pred == 1:
            tp += 1
        elif truth == 0 and pred == 1:
            fp += 1
            errors.append((clip_id, "FP (false alarm)", res["fused_score"], res["stage1_event"]))
        elif truth == 0 and pred == 0:
            tn += 1
        else:
            fn += 1
            errors.append((clip_id, "FN (missed theft)", res["fused_score"], res["stage1_event"]))

    total = tp + fp + tn + fn
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    accuracy = safe_div(tp + tn, total)
    fpr = safe_div(fp, fp + tn)

    print(f"Evaluated {total} labeled clip(s) (missing in results: {len(missing)})")
    if threshold is not None:
        print(f"Threshold override: {threshold:.2f}")
    print("-" * 44)
    print(f"TP (caught theft):  {tp:3d}   FP (false alarm): {fp:3d}")
    print(f"FN (missed theft):  {fn:3d}   TN (true normal): {tn:3d}")
    print("-" * 44)
    print(f"Precision:          {precision:.3f}  (when it alerts, how often it's right)")
    print(f"Recall:             {recall:.3f}  (of real thefts, how many it caught)")
    print(f"F1 Score:           {f1:.3f}  (balance of precision & recall)")
    print(f"Accuracy:           {accuracy:.3f}")
    print(f"False Alarm Rate:   {fpr:.3f}  (lower is better)")

    if errors:
        print("\nMistakes to inspect:")
        for clip_id, err_type, score, event in errors:
            print(f"  - {clip_id}: {err_type} | fused={score} | stage1={event}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pipeline predictions against ground-truth labels.")
    parser.add_argument("--results", default="outputs/results.csv", help="Path to pipeline results CSV.")
    parser.add_argument("--labels", default="labels.csv", help="Path to ground-truth CSV (columns: clip_id,label).")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional threshold override (0..1) to test different sensitivity without re-running models.",
    )
    args = parser.parse_args()
    evaluate(args.results, args.labels, threshold=args.threshold)


if __name__ == "__main__":
    main()
