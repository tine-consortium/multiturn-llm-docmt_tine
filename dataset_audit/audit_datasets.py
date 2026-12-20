import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
RESULTS = ROOT / "dataset_audit/results"

LANGUAGES = ["en-zh", "en-es", "en-ca"]

DATASETS = ["wmt24", "wmt24pp"]

MODEL_ALIASES = {
    "Llama-3.1-8B-Instruct": [
        "llama-3.1-8b-instruct", "llama"
    ],
    "Qwen2.5-7B-Instruct": [
        "qwen2.5-7b-instruct", "qwen2-7b", "qwen"
    ],
    "Gemma-7B-IT": [
        "gemma-7b-it", "gemma"
    ],
    "EuroLLM-22B": [
        "eurollm-22b", "eurollm2512"
    ],
    "SalamandraTA-7B": [
        "salamandrata-7b", "salamandra"
    ],
    "EuroLLM-9B": [
        "eurollm-9b", "eurollm9b"
    ],
    "Qwen3.5-9B": [
        "qwen3.5-9b", "qwen35-9b"
    ],
    "TranslateGemma-12B": [
        "translategemma-12b", "translategemma"
    ],
    "Qwen3.5-27B": [
        "qwen3.5-27b", "qwen35-27b"
    ],
    "Gemma-3-27B": [
        "gemma-3-27b", "gemma3-27b"
    ],
}


def normalize_text(value):
    if isinstance(value, list):
        value = " ".join(value)

    return " ".join(value.split())


def load_documents(path):
    return path.read_text(
        encoding="utf-8"
    ).strip().split("\n\n")


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def load_datasets():

    datasets = {}

    for lang in LANGUAGES:

        target = lang.split("-")[1]
        datasets[lang] = {}

        for dataset in DATASETS:

            folder = ROOT / f"{dataset}_processed"

            src_path = folder / f"{dataset}_{lang}.en.txt"
            ref_path = folder / f"{dataset}_{lang}.{target}.txt"

            if not src_path.exists() or not ref_path.exists():
                continue

            datasets[lang][dataset] = {
                "source": load_documents(src_path),
                "reference": load_documents(ref_path),
            }

    return datasets


def identify_model(path):

    text = str(path.relative_to(OUTPUTS)).lower()

    aliases = [
        (alias, model)
        for model, names in MODEL_ALIASES.items()
        for alias in names
    ]

    # Match more specific model names first
    aliases.sort(key=lambda x: len(x[0]), reverse=True)

    for alias, model in aliases:

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(alias)
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, text):
            return model

    return "UNKNOWN"


def identify_language(path):

    name = path.name.lower()

    for lang in LANGUAGES:
        if lang in name:
            return lang

    return "UNKNOWN"


def identify_setting(path):

    name = path.name.lower()

    patterns = {
        "source-primed": (
            r"source[-_]?primed?|sourceprime|"
            r"(?<![a-z])source(?![a-z])"
        ),
        "multi-turn": (
            r"multi[-_]?turn|"
            r"(?<![a-z])mturn(?![a-z])"
        ),
        "single-turn": (
            r"single[-_]?turn|"
            r"(?<![a-z])single(?![a-z])"
        ),
        "segment": (
            r"(?<![a-z])(?:segment|seg)(?![a-z])"
        ),
    }

    for setting, pattern in patterns.items():
        if re.search(pattern, name):
            return setting

    return "UNKNOWN"


def compare_documents(saved, expected):

    saved = [normalize_text(doc) for doc in saved]
    expected = [normalize_text(doc) for doc in expected]

    # Remove CANARY if present
    if saved and saved[0].startswith("CANARY GUID"):
        saved = saved[1:]

    if expected and expected[0].startswith("CANARY GUID"):
        expected = expected[1:]

    matches = sum(
        a == b for a, b in zip(saved, expected)
    )

    total = max(len(saved), len(expected))

    rate = matches / total if total else 0

    exact = saved == expected and bool(expected)

    return rate, exact


def identify_dataset(documents, candidates, field):

    scores = {}
    exact_matches = []

    for dataset, data in candidates.items():

        rate, exact = compare_documents(
            documents,
            data[field]
        )

        scores[dataset] = round(rate * 100, 4)

        if exact:
            exact_matches.append(dataset)

    if len(exact_matches) == 1:
        label = exact_matches[0]

    elif len(exact_matches) > 1:
        label = "AMBIGUOUS:" + "|".join(exact_matches)

    else:
        label = "UNMATCHED"

    return label, scores


def audit_file(path, datasets):

    model = identify_model(path)
    lang = identify_language(path)
    setting = identify_setting(path)

    result = {
        "model": model,
        "language": lang,
        "setting": setting,
        "source_dataset": "",
        "reference_dataset": "",
        "source_match_rates": "",
        "reference_match_rates": "",
        "documents": "",
        "source_segments": "",
        "segment_count_mismatches": "",
        "status": "",
        "file_path": str(path.relative_to(ROOT)),
    }

    if lang not in datasets:
        result["status"] = "UNKNOWN_LANGUAGE"
        return result

    if model == "UNKNOWN":
        result["status"] = "UNKNOWN_MODEL"
        return result

    try:

        rows = load_jsonl(path)

        sources = [
            row["original"] for row in rows
        ]

        references = [
            row.get("reference_split", row.get("reference"))
            for row in rows
        ]

        source_dataset, source_scores = identify_dataset(
            sources,
            datasets[lang],
            "source"
        )

        ref_dataset, ref_scores = identify_dataset(
            references,
            datasets[lang],
            "reference"
        )

        result["source_dataset"] = source_dataset
        result["reference_dataset"] = ref_dataset

        result["source_match_rates"] = json.dumps(
            source_scores
        )

        result["reference_match_rates"] = json.dumps(
            ref_scores
        )

        result["documents"] = len(rows)

        if all(isinstance(src, list) for src in sources):

            result["source_segments"] = sum(
                len(src) for src in sources
            )

            result["segment_count_mismatches"] = sum(
                not (
                    isinstance(row.get("translation_split"), list)
                    and isinstance(row.get("reference_split"), list)
                    and len(row["original"])
                    == len(row["translation_split"])
                    == len(row["reference_split"])
                )
                for row in rows
            )

        if "UNMATCHED" in (source_dataset, ref_dataset):
            result["status"] = "UNMATCHED"

        elif (
            source_dataset.startswith("AMBIGUOUS")
            or ref_dataset.startswith("AMBIGUOUS")
        ):
            result["status"] = "AMBIGUOUS"

        elif source_dataset != ref_dataset:
            result["status"] = "DATASET_MISMATCH"

        else:
            result["status"] = "MATCH"

    except Exception as error:
        result["status"] = f"ERROR: {error}"

    return result


def main():

    datasets = load_datasets()

    print("Available datasets:")

    for lang, candidates in datasets.items():
        print(lang, list(candidates))

    files = sorted(OUTPUTS.rglob("*gen.jsonl"))

    # Exclude derived evaluation files
    excluded_dirs = {
        "document_length_quantiles",
        "ltcr1_segment_level",
        "ltcr1_sentence_level",
        "gemma_sentence_alignment",
        "llama_sentence_alignment",
        "qwen_sentence_alignment",
    }

    files = [
        path for path in files
        if not excluded_dirs.intersection(
            path.relative_to(OUTPUTS).parts
        )
    ]

    results = []

    for path in files:

        result = audit_file(path, datasets)
        results.append(result)

        print(
            f"{result['model']:25} "
            f"{result['language']:6} "
            f"{result['setting']:15} "
            f"SRC={result['source_dataset']:12} "
            f"REF={result['reference_dataset']:12} "
            f"{result['status']}"
        )

    if not results:
        print("No generation files found.")
        return

    RESULTS.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS / "dataset_audit.csv"

    with output_path.open(
        "x", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nTotal files checked: {len(results)}")
    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
