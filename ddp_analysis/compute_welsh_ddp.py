
import argparse
import json
import sys
import os
from pathlib import Path
from tqdm import tqdm

# Import the official DDP implementation
DDP_ROOT = Path(os.environ["DDP_ROOT"]).expanduser().resolve()
sys.path.insert(0, str(DDP_ROOT))

from ddp.core import compute_discourse_dependency
from ddp.extractors import SpacyExtractor


ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "welsh": ROOT / "data/en-cy/en-cy_wmt24_reconstructed_segments.en.txt",
    "wmt24": ROOT / "wmt24_processed/wmt24_en-zh.en.txt",
    "wmt24pp": ROOT / "wmt24pp_processed/wmt24pp_en-ca.en.txt",
}


def load_documents(path):
    """Follow the original TINE segment splitting logic."""
    content = path.read_text(encoding="utf-8")

    documents = content.strip().split("\n\n")

    return [doc.split("\n") for doc in documents]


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


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["welsh"],
        required=True,
    )

    args = parser.parse_args()

    dataset = args.dataset
    source_path = DATASETS[dataset]

    documents = load_documents(source_path)

    # Welsh dataset does not contain a CANARY document
    assert not documents[0][0].startswith("CANARY GUID")

    # Check the original document and segment structure
    assert len(documents) == 170

    assert all(
        seg.strip()
        for doc in documents
        for seg in doc
    ), "Empty source segment detected"

    num_segments = sum(len(doc) for doc in documents)

    assert num_segments == 943, (
        f"Unexpected segment count: {num_segments}"
    )

    print(f"Dataset: {dataset}")
    print(f"Documents: {len(documents)}")
    print(f"Segments: {num_segments}")

    # Load the official spaCy backend once
    extractor = SpacyExtractor("en_core_web_trf")

    results = []
    global_seg_id = 0

    for doc_id, segments in enumerate(
        tqdm(documents, desc=f"DDP {dataset}")
    ):

        doc = compute_discourse_dependency(
            str(doc_id),
            segments,
            extractor,
        )

        assert len(doc.seg_dds) == len(segments)

        for seg_id, seg in enumerate(doc.seg_dds):

            assert seg.seg_idx == seg_id
            assert seg.text == segments[seg_id]

            results.append({
                "dataset": dataset,
                "doc_id": doc_id,
                "original_doc_id": doc_id,
                "seg_id": seg_id,
                "global_seg_id": global_seg_id,
                "source": seg.text,
                "num_sentences": len(seg.sentences),
                "ddp_score": seg.ddp,
                "ddp_stratum": get_ddp_stratum(seg.ddp),
            })

            global_seg_id += 1

    assert len(results) == num_segments

    output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{dataset}_ddp.jsonl"

    with output_path.open("x", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {len(results)} segments to {output_path}")


if __name__ == "__main__":
    main()
