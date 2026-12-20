import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "ddp_analysis/results"


DDP_FILES = {
    "en-zh": RESULTS / "wmt24_ddp.jsonl",
    "en-es": RESULTS / "wmt24_ddp.jsonl",
    "en-ca": RESULTS / "wmt24pp_ddp.jsonl",
    "en-cy": RESULTS / "welsh_ddp.jsonl",
}

REFERENCE_FILES = {
    "en-zh": ROOT / "wmt24_processed/wmt24_en-zh.zh.txt",
    "en-es": ROOT / "wmt24_processed/wmt24_en-es.es.txt",
    "en-ca": ROOT / "wmt24pp_processed/wmt24pp_en-ca.ca.txt",
    "en-cy": ROOT / "data/en-cy/en-cy_wmt24_reconstructed_segments.cy.txt",
}

DATASET_OVERRIDES = {}

SETTINGS = ["segment", "mturn", "sourceprime"]

TRANSLATION_FILES = {}

for setting in SETTINGS:

    gemma_suffix = {
        "segment": "segment_promptfix_20261026",
        "mturn": "mturn_promptfix_20261026",
        "sourceprime": "sourceprime_20261023",
    }[setting]

    welsh_setting = {
        "segment": "segment",
        "mturn": "mturn",
        "sourceprime": "sourceprime_mturn",
    }[setting]

    TRANSLATION_FILES[setting] = {
        "gemma3_27b": {
            "en-zh": ROOT / "outputs/Gemma-3-27B-it"
            / f"wmt2024_en-zh_{gemma_suffix}_gen.jsonl",
        },
        "qwen35_9b": {
            "en-es": ROOT / "outputs/Qwen3.5-9B"
            / f"wmt2024_en-es_{setting}_20261021_gen.jsonl",
        },
        "translategemma12b": {
            "en-ca": ROOT / "outputs/translategemma-12b-it"
            / f"wmt2024pp_en-ca_{setting}_20261022_gen.jsonl",
        },
        "salamandra": {
            "en-cy": ROOT / "outputs/salamandraTA-7b-instruct"
            / f"en-cy_{welsh_setting}_gen.jsonl",
        },
        "qwen35_27b": {
            "en-cy": ROOT / "outputs/Qwen3.5-27B"
            / f"en-cy_{welsh_setting}._gen.jsonl",
        },
    }


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def align_data(model, lang, translation_path):

    override = DATASET_OVERRIDES.get((model, lang), {})

    ddp_path = override.get("ddp", DDP_FILES[lang])

    reference_path = override.get(
        "reference", REFERENCE_FILES[lang]
    )

    ddp_rows = load_jsonl(ddp_path)
    translation_docs = load_jsonl(translation_path)

    reference_docs = [
        doc.split("\n")
        for doc in reference_path.read_text(encoding="utf-8")
        .strip()
        .split("\n\n")
    ]


    expected_segments = 943 if lang == "en-cy" else 997

    if lang == "en-cy":
        assert len(translation_docs) == 170
        assert len(reference_docs) == 170
        assert not translation_docs[0]["original"][0].startswith(
            "CANARY GUID"
        )
    else:
        assert len(translation_docs) == 171
        assert len(reference_docs) == 171

        assert len(translation_docs[0]["original"]) == 1
        assert translation_docs[0]["original"][0].startswith(
            "CANARY GUID"
        )

        translation_docs = translation_docs[1:]
        reference_docs = reference_docs[1:]

    assert len(ddp_rows) == expected_segments
    assert len(translation_docs) == 170
    assert len(reference_docs) == 170

    # Build DDP lookup table
    ddp_lookup = {
        (row["doc_id"], row["seg_id"]): row
        for row in ddp_rows
    }

    assert len(ddp_lookup) == len(ddp_rows)

    aligned_rows = []

    for doc_id, doc in enumerate(translation_docs):

        sources = doc["original"]
        translations = doc["translation_split"]
        references = doc["reference_split"]

        # Check segment counts within each document
        assert (
            len(sources)
            == len(translations)
            == len(references)
        ), f"Segment count mismatch: {model}, {lang}, doc {doc_id}"

        # Check reference against original dataset
        assert references == reference_docs[doc_id], (
            f"Reference mismatch: {model}, {lang}, doc {doc_id}"
        )

        for seg_id, (src, mt, ref) in enumerate(
            zip(sources, translations, references)
        ):

            key = (doc_id, seg_id)
            assert key in ddp_lookup

            ddp = ddp_lookup[key]

            # Verify exact source alignment
            assert src == ddp["source"], (
                f"Source mismatch: {model}, {lang}, "
                f"doc {doc_id}, seg {seg_id}"
            )

            aligned_rows.append({
                "model": model,
                "language_direction": lang,
                "dataset": ddp["dataset"],
                "doc_id": doc_id,
                "seg_id": seg_id,
                "global_seg_id": ddp["global_seg_id"],
                "source": src,
                "translation": mt,
                "reference": ref,
                "ddp_score": ddp["ddp_score"],
                "ddp_stratum": ddp["ddp_stratum"],
            })

    assert len(aligned_rows) == expected_segments

    assert {
        (row["doc_id"], row["seg_id"])
        for row in aligned_rows
    } == set(ddp_lookup)

    return aligned_rows


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--setting",
        choices=list(TRANSLATION_FILES.keys()),
        required=True,
    )

    args = parser.parse_args()
    setting = args.setting

    output_dir = RESULTS / "new_models" / setting / "aligned"
    translation_files = TRANSLATION_FILES[setting]

    all_results = {}

    print(f"Translation setting: {setting}")

    # Validate all five combinations before saving
    for model, languages in translation_files.items():
        for lang, path in languages.items():

            print(f"\nAligning {model} {lang}...")

            rows = align_data(model, lang, path)

            for row in rows:
                row["setting"] = setting

            all_results[(model, lang)] = rows

            print(f"Validation passed: {len(rows)} segments")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Prevent overwriting existing results
    for model, lang in all_results:
        output_path = output_dir / f"{model}_{lang}_aligned.jsonl"

        if output_path.exists():
            raise FileExistsError(output_path)

    for (model, lang), rows in all_results.items():

        output_path = output_dir / f"{model}_{lang}_aligned.jsonl"

        with output_path.open("x", encoding="utf-8") as f:
            for row in rows:
                f.write(
                    json.dumps(row, ensure_ascii=False) + "\n"
                )

        print(f"Saved: {output_path}")

    print(f"\nAll {setting} alignments completed successfully.")


if __name__ == "__main__":
    main()
