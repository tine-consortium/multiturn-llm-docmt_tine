
#!/usr/bin/env python3
"""
Create document-length quintiles for TINE MT evaluation.

Datasets:
    WMT24 EN-ZH:  171 docs -> skip CANARY -> 170
    WMT24 EN-ES:  171 docs -> skip CANARY -> 170
    WMT24++ EN-CA: 171 docs -> skip CANARY -> 170
    Welsh EN-CY:  170 docs -> keep all -> 170

Each dataset is divided into 5 equal-size groups
of 34 documents, ordered by source document length.

Input format:
    One document consists of one or more lines.
    Documents are separated by blank lines.

Length definition:
    Whitespace-separated source tokens (words).
"""

from pathlib import Path
from statistics import median
import csv
import json
import re


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "wmt24_en_zh": {
        "path": ROOT / "wmt24_processed/wmt24_en-zh.en.txt",
        "skip_first": True,
    },
    "wmt24_en_es": {
        "path": ROOT / "wmt24_processed/wmt24_en-es.en.txt",
        "skip_first": True,
    },
    "wmt24pp_en_ca": {
        "path": ROOT / "wmt24pp_processed/wmt24pp_en-ca.en.txt",
        "skip_first": True,
    },
    "welsh_en_cy": {
        "path": ROOT / (
            "data/en-cy/"
            "en-cy_wmt24_reconstructed_segments.en.txt"
        ),
        "skip_first": False,
    },
}

OUTPUT_DIR = ROOT / "outputs/document_length_quantiles"

N_QUANTILES = 5
EXPECTED_DOCS = 170


# ============================================================
# 2. LOAD DOCUMENTS
# ============================================================

def load_documents(path):
    """
    Read documents separated by blank lines.

    Example:
        CANARY GUID ...

        Document 1 segment 1
        Document 1 segment 2

        Document 2 segment 1
        Document 2 segment 2
    """

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    text = path.read_text(encoding="utf-8-sig")

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Split on empty or whitespace-only lines
    documents = re.split(r"\n[ \t]*\n+", text.strip())

    return [
        doc.strip()
        for doc in documents
        if doc.strip()
    ]


# ============================================================
# 3. DOCUMENT LENGTH
# ============================================================

def count_tokens(text):
    """
    Count whitespace-separated source tokens.

    This is a model-independent length measure.
    It is not a model tokenizer's subword count.
    """
    return len(text.split())


# ============================================================
# 4. CREATE QUANTILES
# ============================================================

def create_quantiles(dataset_name, config):

    documents = load_documents(config["path"])

    print("\n" + "=" * 65)
    print(f"Dataset: {dataset_name}")
    print(f"File: {config['path']}")
    print(f"Original document count: {len(documents)}")

    expected_original = (
        EXPECTED_DOCS + 1
        if config["skip_first"]
        else EXPECTED_DOCS
    )

    if len(documents) != expected_original:
        raise ValueError(
            f"{dataset_name}: Expected {expected_original} "
            f"documents, found {len(documents)}. "
            "Check the blank-line separators."
        )

    # Keep original zero-based indices
    indexed_documents = list(enumerate(documents))

    # Remove the first CANARY document when required
    if config["skip_first"]:
        first_doc = documents[0]

        if not first_doc.lstrip().startswith("CANARY GUID"):
            raise ValueError(
                f"{dataset_name}: First document does not "
                "start with 'CANARY GUID'. Refusing to skip it."
            )

        indexed_documents = indexed_documents[1:]
        print("Skipped first CANARY document.")

    if len(indexed_documents) != EXPECTED_DOCS:
        raise ValueError(
            f"{dataset_name}: Expected {EXPECTED_DOCS} "
            f"valid documents, got {len(indexed_documents)}"
        )

    records = []

    for original_idx, document in indexed_documents:

        length = count_tokens(document)

        if length == 0:
            raise ValueError(
                f"{dataset_name}: Empty document at "
                f"original index {original_idx}"
            )

        records.append({
            "dataset": dataset_name,
            "original_row_index": original_idx,
            "evaluation_index": (
                original_idx - 1
                if config["skip_first"]
                else original_idx
            ),
            "source_tokens": length,
            "num_segments": len(document.splitlines()),
        })

    # Sort by source document length
    # Break ties using original document index
    records.sort(
        key=lambda r: (
            r["source_tokens"],
            r["original_row_index"],
        )
    )

    if EXPECTED_DOCS % N_QUANTILES != 0:
        raise ValueError(
            "Document count must be divisible by N_QUANTILES"
        )

    group_size = EXPECTED_DOCS // N_QUANTILES

    # Assign Q1 (shortest) to Q5 (longest)
    for rank, record in enumerate(records):
        record["length_rank"] = rank + 1
        record["quantile"] = f"Q{rank // group_size + 1}"

    # Restore original dataset order
    records.sort(
        key=lambda r: r["original_row_index"]
    )

    return records


# ============================================================
# 5. SAVE RESULTS
# ============================================================

def save_results(dataset_name, records):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = (
        OUTPUT_DIR / f"{dataset_name}_quantiles.csv"
    )

    json_path = (
        OUTPUT_DIR / f"{dataset_name}_quantiles.json"
    )

    fieldnames = [
        "dataset",
        "original_row_index",
        "evaluation_index",
        "source_tokens",
        "num_segments",
        "length_rank",
        "quantile",
    ]

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(records)

    with json_path.open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            records,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nSaved CSV:  {csv_path}")
    print(f"Saved JSON: {json_path}")


# ============================================================
# 6. PRINT STATISTICS
# ============================================================

def print_statistics(dataset_name, records):

    print(f"\nQuantile statistics: {dataset_name}")
    print("-" * 65)

    print(
        f"{'Group':<8}"
        f"{'Docs':<8}"
        f"{'Min':<10}"
        f"{'Median':<12}"
        f"{'Max':<10}"
    )

    print("-" * 65)

    for q in range(1, N_QUANTILES + 1):

        group = [
            r for r in records
            if r["quantile"] == f"Q{q}"
        ]

        lengths = [
            r["source_tokens"]
            for r in group
        ]

        print(
            f"Q{q:<7}"
            f"{len(group):<8}"
            f"{min(lengths):<10}"
            f"{median(lengths):<12.1f}"
            f"{max(lengths):<10}"
        )

    print("-" * 65)


# ============================================================
# 7. MAIN
# ============================================================

def main():

    all_results = {}

    for dataset_name, config in DATASETS.items():

        records = create_quantiles(
            dataset_name,
            config,
        )

        save_results(dataset_name, records)

        print_statistics(dataset_name, records)

        all_results[dataset_name] = records

    combined_path = OUTPUT_DIR / "all_quantiles.json"

    with combined_path.open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            all_results,
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Verify each dataset has exactly 34 docs per quantile
    for name, records in all_results.items():

        for q in range(1, N_QUANTILES + 1):

            count = sum(
                r["quantile"] == f"Q{q}"
                for r in records
            )

            assert count == 34, (
                f"{name} Q{q}: Expected 34, got {count}"
            )

    # Check that EN-ZH and EN-ES use the same grouping
    # when their source documents are identical.
    zh = all_results["wmt24_en_zh"]
    es = all_results["wmt24_en_es"]

    zh_map = {
        r["original_row_index"]: (
            r["source_tokens"],
            r["quantile"],
        )
        for r in zh
    }

    es_map = {
        r["original_row_index"]: (
            r["source_tokens"],
            r["quantile"],
        )
        for r in es
    }

    if zh_map == es_map:
        print(
            "\nEN-ZH and EN-ES have identical "
            "document-length quantile assignments."
        )
    else:
        print(
            "\nWARNING: EN-ZH and EN-ES have different "
            "lengths or quantile assignments. "
            "Check whether their source documents match."
        )

    print("\n" + "=" * 65)
    print("SUCCESS: All datasets grouped into 5 quantiles.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
