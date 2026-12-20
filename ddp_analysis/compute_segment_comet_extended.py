import argparse
import json
from pathlib import Path
from comet import download_model, load_from_checkpoint

ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "results" / "new_models"

MODEL_NAME = "Unbabel/wmt22-comet-da"


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def compute_comet(model, input_path):

    rows = load_jsonl(input_path)

    lang = rows[0]["language_direction"]

    expected_segments = {
        "en-zh": 997,
        "en-es": 997,
        "en-ca": 997,
        "en-cy": 943,
    }[lang]

    assert len(rows) == expected_segments, (
        f"{lang}: expected {expected_segments}, found {len(rows)}"
    )

    assert all(row["language_direction"] == lang for row in rows)

    # Construct COMET input
    data = [
        {
            "src": row["source"],
            "mt": row["translation"],
            "ref": row["reference"],
        }
        for row in rows
    ]

    # Compute segment-level COMET scores
    predictions = model.predict(data, gpus=1)

    scores = predictions["scores"]

    # Check score alignment
    assert len(scores) == len(rows)

    # Add COMET score to each aligned record
    for row, score in zip(rows, scores):
        row["comet_score"] = float(score)

    avg_score = sum(scores) / len(scores)

    print(f"Segments: {len(rows)}")
    print(f"Average COMET: {avg_score:.6f}")

    return rows


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--setting",
        choices=["segment", "mturn", "sourceprime"],
        required=True,
    )

    args = parser.parse_args()
    setting = args.setting

    input_dir = RESULTS / setting / "aligned"
    output_dir = RESULTS / setting / "comet"

    output_dir.mkdir(parents=True, exist_ok=True)

    input_files = sorted(
        input_dir.glob("*_aligned.jsonl")
    )

    assert len(input_files) == 5, (
        f"Expected 5 files, found {len(input_files)}"
    )

    print(f"Translation setting: {setting}")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")

    # Check all output paths before computing COMET
    for input_path in input_files:

        output_path = output_dir / input_path.name.replace(
            "_aligned.jsonl", "_comet.jsonl"
        )

        if output_path.exists():
            raise FileExistsError(output_path)

    # Load COMET model only once
    model_path = download_model(MODEL_NAME)
    model = load_from_checkpoint(model_path)

    for input_path in input_files:

        print(f"\n========== {input_path.stem} ==========")

        output_path = output_dir / input_path.name.replace(
            "_aligned.jsonl", "_comet.jsonl"
        )

        rows = compute_comet(model, input_path)

        with output_path.open("x", encoding="utf-8") as f:
            for row in rows:
                f.write(
                    json.dumps(row, ensure_ascii=False) + "\n"
                )

        print(f"Saved to {output_path}")

    print(f"\nAll {setting} COMET evaluations completed.")


if __name__ == "__main__":
    main()
