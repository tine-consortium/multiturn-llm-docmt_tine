
#!/usr/bin/env python3

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

QUANTILE_FILE = (
    ROOT
    / "outputs/document_length_quantiles"
    / "welsh_en_cy_quantiles.json"
)

# Existing translation files
TRANSLATION_FILES = {
    "salamandra_document": (
        ROOT / "outputs/salamandraTA-7b-instruct"
        / "en-cy_document_single_gen.jsonl"
    ),
    "salamandra_segment": (
        ROOT / "outputs/salamandraTA-7b-instruct"
        / "en-cy_segment_gen.jsonl"
    ),
    "salamandra_mturn": (
        ROOT / "outputs/salamandraTA-7b-instruct"
        / "en-cy_mturn_gen.jsonl"
    ),
    "salamandra_sourceprime": (
        ROOT / "outputs/salamandraTA-7b-instruct"
        / "en-cy_sourceprime_mturn_gen.jsonl"
    ),
    
}

OUTPUT_DIR = (
    ROOT / "outputs/document_length_quantiles"
    / "extracted_translations"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


with QUANTILE_FILE.open("r", encoding="utf-8") as f:
    quantile_records = json.load(f)

assert len(quantile_records) == 170

for model_mode, path in TRANSLATION_FILES.items():

    if not path.exists():
        print(f"SKIP: File not found: {path}")
        continue

    translations = load_jsonl(path)

    if len(translations) != 170:
        print(
            f"SKIP: {model_mode} has "
            f"{len(translations)} records, expected 170"
        )
        continue

    print(f"\nProcessing: {model_mode}")

    for q in range(1, 6):

        group_name = f"Q{q}"

        selected = [
            record
            for record in quantile_records
            if record["quantile"] == group_name
        ]

        selected.sort(
            key=lambda r: r["evaluation_index"]
        )

        output_path = (
            OUTPUT_DIR
            / f"{model_mode}_{group_name}.jsonl"
        )

        with output_path.open(
            "w", encoding="utf-8"
        ) as f:

            for record in selected:

                idx = record["evaluation_index"]
                item = translations[idx].copy()

                item["evaluation_index"] = idx
                item["source_tokens"] = record["source_tokens"]
                item["quantile"] = group_name

                f.write(
                    json.dumps(
                        item,
                        ensure_ascii=False
                    ) + "\n"
                )

        print(
            f"  {group_name}: "
            f"{len(selected)} documents -> "
            f"{output_path.name}"
        )

print("\nFinished extracting quantile translations.")
