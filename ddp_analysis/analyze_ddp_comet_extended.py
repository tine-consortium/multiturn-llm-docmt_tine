import json
import csv
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "results" / "new_models"

OUTPUT_PATH = RESULTS / "new_models_ddp_comet_summary.csv"

SETTINGS = ["segment", "mturn", "sourceprime"]

STRATA = ["0", "1-4", "5-14", "15-29", "30-49", "50+"]


def get_ddp_stratum(ddp):

    if ddp == 0:
        return "0"
    elif ddp <= 4:
        return "1-4"
    elif ddp <= 14:
        return "5-14"
    elif ddp <= 29:
        return "15-29"
    elif ddp <= 49:
        return "30-49"
    else:
        return "50+"
    
def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def analyze_file(path, setting):

    rows = load_jsonl(path)

    lang = rows[0]["language_direction"]

    expected_segments = {
        "en-zh": 997,
        "en-es": 997,
        "en-ca": 997,
        "en-cy": 943,
    }[lang]

    assert len(rows) == expected_segments

    assert all(
        math.isfinite(row["comet_score"])
        for row in rows
    )

    assert all(
        row["ddp_score"] >= 0
        and row["ddp_stratum"] == get_ddp_stratum(row["ddp_score"])
        for row in rows
    )

    assert all(
        row["language_direction"] == lang
        and row["model"] == rows[0]["model"]
        and row["dataset"] == rows[0]["dataset"]
        and row["setting"] == setting
        for row in rows
    )

    assert len({
        (row["doc_id"], row["seg_id"])
        for row in rows
    }) == expected_segments

    results = []

    for stratum in STRATA:

        group = [
            row for row in rows
            if get_ddp_stratum(row["ddp_score"]) == stratum
        ]

        scores = [
            row["comet_score"]
            for row in group
        ]

        n = len(scores)

        mean_score = mean(scores) if n > 0 else None
        std_score = stdev(scores) if n > 1 else None

        mean_text = f"{mean_score:.6f}" if mean_score is not None else "NA"
        std_text = f"{std_score:.6f}" if std_score is not None else "NA"

        result = {
            "setting": setting,
            "model": rows[0]["model"],
            "language_direction": rows[0]["language_direction"],
            "dataset": rows[0]["dataset"],
            "ddp_stratum": stratum,
            "count": n,
            "mean_comet": mean_score,
            "std_comet": std_score,
        }

        results.append(result)

        print(
            f"DDP {stratum:>4} | "
            f"N = {n:>3} | "
            f"Mean = {mean_text} | "
            f"Std = {std_text}"
        )

    assert sum(r["count"] for r in results) == len(rows)
    return results


def main():

    all_results = []

    for setting in SETTINGS:

        input_dir = RESULTS / setting / "comet"

        input_files = sorted(
            input_dir.glob("*_comet.jsonl")
        )

        assert len(input_files) == 5, (
            f"{setting}: Expected 5 files, "
            f"found {len(input_files)}"
        )

        print(f"\n========== {setting} ==========")

        for path in input_files:

            print(f"\n========== {path.stem} ==========")

            results = analyze_file(path, setting)

            all_results.extend(results)

    assert len(all_results) == 90

    with OUTPUT_PATH.open(
        "x", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(all_results[0].keys())
        )

        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
