import argparse
import csv
import math
from pathlib import Path

import yaml


SEQUENCE_LENGTHS = (4096, 8192, 16384, 32768, 65536)


def summarize_model(results_dir, model_name, task_names):
    scores = {}
    for sequence_length in SEQUENCE_LENGTHS:
        summary_path = (
            results_dir / model_name / "synthetic" / str(sequence_length)
            / "pred" / "summary.csv"
        )
        with summary_path.open(newline="", encoding="utf-8") as summary_file:
            rows = list(csv.reader(summary_file))
        summary_rows = {row[0]: row[1:] for row in rows[1:]}
        if len(summary_rows["Tasks"]) != len(task_names) or set(summary_rows["Tasks"]) != task_names:
            raise ValueError(f"{summary_path} does not contain all 13 RULER tasks.")
        task_scores = [float(score) for score in summary_rows["Score"]]
        if len(task_scores) != len(task_names) or not all(map(math.isfinite, task_scores)):
            raise ValueError(f"{summary_path} must contain one finite score per task.")
        scores[str(sequence_length)] = sum(task_scores) / len(task_scores)
    scores["Avg."] = sum(scores.values()) / len(SEQUENCE_LENGTHS)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True, help="One checkpoint per seed run")
    parser.add_argument("--results_dir", type=Path, default=Path("ruler/results"))
    args = parser.parse_args()

    task_config_path = Path(__file__).resolve().parents[1] / "synthetic.yaml"
    with task_config_path.open(encoding="utf-8") as task_config_file:
        task_names = set(yaml.safe_load(task_config_file))

    rows = []
    for model_name in args.models:
        row = summarize_model(args.results_dir, model_name, task_names)
        rows.append(row)
        print(model_name, {name: round(score, 2) for name, score in row.items()})

    mean = {}
    for name in rows[0]:
        mean[name] = round(sum(row[name] for row in rows) / len(rows), 2)
    print(f"Mean over {len(rows)} runs:", mean)
