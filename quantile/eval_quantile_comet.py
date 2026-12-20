
import csv
import json
from pathlib import Path

from comet import download_model, load_from_checkpoint

BASE = Path("outputs/salamandraTA-7b-instruct")
QUANTILE_DIR = Path("outputs/document_length_quantiles")

DATASETS = {
    "en-zh": ("wmt24_en_zh", "wmt2024_en-zh"),
    "en-es": ("wmt24_en_es", "wmt2024_en-es"),
    "en-ca": ("wmt24pp_en_ca", "wmt2024pp_en-ca"),
}

MODES = ("segment", "mturn", "sourceprime")


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_quantiles(path):
    with path.open(encoding="utf-8") as f:
        metadata = json.load(f)

    if isinstance(metadata, dict):
        if "records" in metadata:
            metadata = metadata["records"]
        elif "documents" in metadata:
            metadata = metadata["documents"]
        else:
            raise ValueError(
                f"Unknown quantile JSON structure: {list(metadata)}"
            )

    assert len(metadata) == 170

    groups = {f"Q{i}": [] for i in range(1, 6)}

    for record in metadata:
        groups[record["quantile"]].append(
            record["evaluation_index"]
        )

    for q, indices in groups.items():
        assert len(indices) == 34, (q, len(indices))
        assert len(set(indices)) == 34

    assert sorted(i for indices in groups.values() for i in indices) == list(range(170))

    return groups


def build_comet_data(docs, indices):
    data = []

    for idx in indices:
        doc = docs[idx]

        src = doc["original"]
        mt = doc["translation_split"]
        ref = doc["reference_split"]

        assert all(isinstance(x, list) for x in (src, mt, ref)), (
            f"Invalid segment field type at document {idx}"
        )

        assert len(src) == len(mt) == len(ref), (
            f"Segment mismatch at document {idx}: "
            f"src={len(src)}, mt={len(mt)}, ref={len(ref)}"
        )

        data.extend(
            {"src": s, "mt": m, "ref": r}
            for s, m, r in zip(src, mt, ref)
        )

    assert data, "Empty COMET input"
    return data


def save_results(results):
    json_path = QUANTILE_DIR / "salamandra_quantile_comet.json"
    csv_path = QUANTILE_DIR / "salamandra_quantile_comet.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "lang_pair",
                "model",
                "setting",
                "quantile",
                "num_documents",
                "num_segments",
                "comet_score",
            ],
        )
        writer.writeheader()
        writer.writerows(results)


def main():
    QUANTILE_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Unbabel/wmt22-comet-da...", flush=True)
    model_path = download_model("Unbabel/wmt22-comet-da")
    model = load_from_checkpoint(model_path)

    results = []

    for lang, (quantile_name, prefix) in DATASETS.items():
        groups = load_quantiles(
            QUANTILE_DIR / f"{quantile_name}_quantiles.json"
        )

        for mode in MODES:
            path = BASE / f"{prefix}_{mode}_20261022_gen.jsonl"
            raw_docs = read_jsonl(path)

            assert len(raw_docs) == 171, (path, len(raw_docs))
            assert "CANARY" in raw_docs[0]["reference"]

            docs = raw_docs[1:]

            for q, indices in groups.items():
                data = build_comet_data(docs, indices)

                print(
                    f"\n========== {lang} | {mode} | {q} "
                    f"| {len(indices)} docs | {len(data)} segments ==========",
                    flush=True,
                )

                prediction = model.predict(data, gpus=1)

                segment_scores = prediction["scores"]
                score = sum(segment_scores) / len(segment_scores)

                print(f"COMET = {score:.6f}", flush=True)

                results.append({
                    "lang_pair": lang,
                    "model": "SalamandraTA-7B",
                    "setting": mode,
                    "quantile": q,
                    "num_documents": len(indices),
                    "num_segments": len(data),
                    "comet_score": score,
                })

                # Save after each completed evaluation
                save_results(results)

    print("\n========== FINAL RESULTS ==========")
    for row in results:
        print(row)

    print(f"\nCompleted {len(results)} COMET evaluations.")
    print(f"Results saved to {QUANTILE_DIR}", flush=True)


if __name__ == "__main__":
    main()
