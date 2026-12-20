import json
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
LTCR_DIR = RESULTS / "ltcr" / "en-zh"

DDP_PATH = RESULTS / "wmt24_document_ddp.jsonl"

LTCR_FILES = [
    LTCR_DIR / "gemma3_27b_segment.json",
    LTCR_DIR / "gemma3_27b_remaining.json",
    LTCR_DIR / "eurollm2512_all.json",
]

OUTPUT_PATH = LTCR_DIR / "ddp_ltcr_summary.csv"

STRATA = ["0", "(0,1]", "(1,3]", "(3,5]", ">5"]

EXPECTED_COUNTS = {
    "0": 20,
    "(0,1]": 72,
    "(1,3]": 36,
    "(3,5]": 22,
    ">5": 20,
}


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_document_ddp():

    rows = load_jsonl(DDP_PATH)

    assert len(rows) == 170

    lookup = {
        row["original_doc_id"]: row
        for row in rows
    }

    assert set(lookup) == set(range(1, 171))

    for row in rows:
        assert math.isfinite(row["mean_ddp"])
        assert row["mean_ddp"] >= 0

    for stratum in STRATA:
        count = sum(
            row["ddp_stratum"] == stratum
            for row in rows
        )
        assert count == EXPECTED_COUNTS[stratum]

    return lookup


def analyze_configuration(result, ddp_lookup):

    documents = result["document_results"]

    assert len(documents) == 170
    assert {
        doc["original_doc_id"]
        for doc in documents
    } == set(ddp_lookup)

    aligned = []

    for doc in documents:

        ddp = ddp_lookup[doc["original_doc_id"]]

        assert 0 <= doc["exact"] <= doc["fuzzy"] <= doc["total"]

        aligned.append({
            **doc,
            "mean_ddp": ddp["mean_ddp"],
            "ddp_stratum": ddp["ddp_stratum"],
        })

    results = []

    for stratum in STRATA:

        group = [
            doc for doc in aligned
            if doc["ddp_stratum"] == stratum
        ]

        n = len(group)

        assert n == EXPECTED_COUNTS[stratum]

        valid = sum(doc["total"] > 0 for doc in group)

        exact = sum(doc["exact"] for doc in group)
        fuzzy = sum(doc["fuzzy"] for doc in group)
        total = sum(doc["total"] for doc in group)

        ltcr1 = exact / total if total > 0 else None
        ltcr1f = fuzzy / total if total > 0 else None

        row = {
            "model": result["model"],
            "setting": result["mode"],
            "language_direction": "en-zh",
            "dataset": "wmt24",
            "ddp_stratum": stratum,
            "num_documents": n,
            "valid_documents": valid,
            "undefined_documents": n - valid,
            "coverage": valid / n,
            "exact": exact,
            "fuzzy": fuzzy,
            "total": total,
            "LTCR-1": ltcr1,
            "LTCR-1f": ltcr1f,
        }

        results.append(row)

        ltcr1_text = f"{ltcr1:.6f}" if ltcr1 is not None else "NA"
        ltcr1f_text = f"{ltcr1f:.6f}" if ltcr1f is not None else "NA"

        print(
            f"DDP {stratum:>6} | "
            f"Docs = {n:>3} | "
            f"Valid = {valid:>3} | "
            f"Coverage = {valid/n:>7.2%} | "
            f"Total = {total:>4} | "
            f"LTCR-1 = {ltcr1_text} | "
            f"LTCR-1f = {ltcr1f_text}"
        )

    assert sum(r["num_documents"] for r in results) == 170

    for key in ["exact", "fuzzy", "total"]:
        assert sum(r[key] for r in results) == sum(
            doc[key] for doc in documents
        )

    return results


def main():

    ddp_lookup = load_document_ddp()

    all_results = []
    configurations = set()

    for path in LTCR_FILES:

        with path.open(encoding="utf-8") as f:
            results = json.load(f)

        for result in results:

            key = (result["model"], result["mode"])

            assert key not in configurations
            configurations.add(key)

            print(
                f"\n========== "
                f"{result['model']} | {result['mode']}"
                f" =========="
            )

            all_results.extend(
                analyze_configuration(result, ddp_lookup)
            )

    assert len(configurations) == 6
    assert len(all_results) == 30

    assert sum(
        r["num_documents"] for r in all_results
    ) == 1020

    with OUTPUT_PATH.open(
        "x", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(all_results[0].keys())
        )

        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
