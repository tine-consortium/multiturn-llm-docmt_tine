import json
import math
import os
from pathlib import Path

BASE = Path("data/en-cy")
SAMPLE = BASE / "en-cy_wmt24_matched_seed42.jsonl"
ALIGNED = BASE / "vecalign_full/aligned_groups.jsonl"
SENTENCES = BASE / "vecalign_full/sentences.jsonl"

OUTPUT = BASE / "en-cy_wmt24_reconstructed_segments.jsonl"
STATS = BASE / "en-cy_wmt24_reconstruction_stats.json"


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def word_count(text):
    return len(text.split())


def validate_indices(groups, sentences, doc_id):
    for lang, key in [("en", "en_indices"), ("cy", "cy_indices")]:
        n = len(sentences[f"{lang}_sentences"])
        actual = [
            index
            for group in groups
            for index in group[key]
        ]
        expected = list(range(n))

        if actual != expected:
            raise ValueError(
                f"{doc_id}: {lang} sentence indices are not "
                "complete, unique, and ordered"
            )


def reconstruct(groups, target):
    """
    Partition consecutive aligned groups into segments.

    Constraints:
      - Never split an aligned group.
      - Every segment must have nonempty EN and CY.
      - Minimize squared deviations from equal EN word counts.
      - Prefer the largest feasible segment count <= target.
    """
    n = len(groups)

    if n == 0:
        raise ValueError("No aligned groups")

    en_words = [
        word_count(g["source"]) for g in groups
    ]
    has_en = [
        bool(g["source"].strip()) for g in groups
    ]
    has_cy = [
        bool(g["reference"].strip()) for g in groups
    ]

    total_words = sum(en_words)

    if total_words == 0:
        raise ValueError("Document has no English words")

    prefix_words = [0]
    prefix_en = [0]
    prefix_cy = [0]

    for i in range(n):
        prefix_words.append(prefix_words[-1] + en_words[i])
        prefix_en.append(prefix_en[-1] + int(has_en[i]))
        prefix_cy.append(prefix_cy[-1] + int(has_cy[i]))

    def valid_segment(i, j):
        return (
            prefix_en[j] > prefix_en[i]
            and prefix_cy[j] > prefix_cy[i]
        )

    # Maximum number of valid segments under the empty-side constraint.
    max_dp = [-1] * (n + 1)
    max_dp[0] = 0

    for j in range(1, n + 1):
        for i in range(j):
            if max_dp[i] >= 0 and valid_segment(i, j):
                max_dp[j] = max(max_dp[j], max_dp[i] + 1)

    if max_dp[n] < 1:
        raise ValueError("No valid bilingual segmentation")

    k = min(int(target), max_dp[n])
    ideal = total_words / k

    # DP for exactly k segments.
    # dp[t][j] = minimum cost for first j groups in t segments.
    inf = float("inf")
    dp = [[inf] * (n + 1) for _ in range(k + 1)]
    back = [[None] * (n + 1) for _ in range(k + 1)]
    dp[0][0] = 0.0

    for t in range(1, k + 1):
        for j in range(t, n + 1):
            for i in range(t - 1, j):
                if not valid_segment(i, j):
                    continue

                if math.isinf(dp[t - 1][i]):
                    continue

                length = prefix_words[j] - prefix_words[i]
                cost = (length - ideal) ** 2

                candidate = dp[t - 1][i] + cost

                if candidate < dp[t][j]:
                    dp[t][j] = candidate
                    back[t][j] = i

    if math.isinf(dp[k][n]):
        raise ValueError(
            f"Could not reconstruct {k} segments"
        )

    boundaries = []
    j = n

    for t in range(k, 0, -1):
        i = back[t][j]
        if i is None:
            raise ValueError("Broken DP backtracking")
        boundaries.append((i, j))
        j = i

    boundaries.reverse()

    if boundaries[0][0] != 0 or boundaries[-1][1] != n:
        raise ValueError("Incomplete segment boundaries")

    segments = []

    for seg_idx, (start, end) in enumerate(boundaries):
        chunk = groups[start:end]

        source = " ".join(
            g["source"].strip()
            for g in chunk
            if g["source"].strip()
        )

        reference = " ".join(
            g["reference"].strip()
            for g in chunk
            if g["reference"].strip()
        )

        if not source or not reference:
            raise ValueError("Empty reconstructed segment")

        en_indices = [
            x for g in chunk for x in g["en_indices"]
        ]
        cy_indices = [
            x for g in chunk for x in g["cy_indices"]
        ]

        segments.append({
            "segment_id": seg_idx,
            "source": source,
            "reference": reference,
            "source_words": word_count(source),
            "reference_words": word_count(reference),
            "en_sentence_indices": en_indices,
            "cy_sentence_indices": cy_indices,
            "aligned_group_start": start,
            "aligned_group_end": end,
            "num_aligned_groups": end - start,
        })

    return segments, max_dp[n]


def main():
    sample = load_jsonl(SAMPLE)
    aligned = load_jsonl(ALIGNED)
    sentences = load_jsonl(SENTENCES)

    if not (len(sample) == len(aligned) == len(sentences) == 170):
        raise ValueError("Expected 170 documents in all inputs")

    aligned_by_row = {d["row_id"]: d for d in aligned}
    sentences_by_row = {d["row_id"]: d for d in sentences}

    if (
        len(aligned_by_row) != 170
        or len(sentences_by_row) != 170
    ):
        raise ValueError("Duplicate row IDs")

    results = []
    per_doc_stats = []

    for idx, doc in enumerate(sample):
        row_id = doc["row_id"]
        alignment = aligned_by_row[row_id]
        sentence_doc = sentences_by_row[row_id]

        doc_id = alignment["doc_id"]

        if sentence_doc["doc_id"] != doc_id:
            raise ValueError(f"{doc_id}: doc_id mismatch")

        groups = alignment["aligned_groups"]
        validate_indices(groups, sentence_doc, doc_id)

        target = int(doc["target_segments"])

        segments, max_feasible = reconstruct(groups, target)

        actual = len(segments)

        # Verify exact sentence coverage after reconstruction.
        for lang in ["en", "cy"]:
            key = f"{lang}_sentence_indices"
            indices = [
                x for seg in segments for x in seg[key]
            ]
            expected = list(
                range(len(sentence_doc[f"{lang}_sentences"]))
            )
            if indices != expected:
                raise ValueError(
                    f"{doc_id}: reconstructed {lang} coverage mismatch"
                )

        # Verify document text against the aligned groups.
        for lang, text_key in [
            ("en", "source"),
            ("cy", "reference"),
        ]:
            before = " ".join(
                g[text_key].strip()
                for g in groups
                if g[text_key].strip()
            )
            after = " ".join(
                s[text_key] for s in segments
            )

            if before != after:
                raise ValueError(
                    f"{doc_id}: {lang} text changed during reconstruction"
                )

        result = {
            "doc_id": doc_id,
            "row_id": row_id,
            "wmt_document_id": doc.get("wmt_document_id"),
            "target_segments": target,
            "actual_segments": actual,
            "num_aligned_groups": len(groups),
            "max_feasible_segments": max_feasible,
            "source": doc["source"],
            "reference": doc["reference"],
            "segments": segments,
        }

        results.append(result)

        stat = {
            "doc_id": doc_id,
            "row_id": row_id,
            "target_segments": target,
            "actual_segments": actual,
            "shortage": target - actual,
            "num_aligned_groups": len(groups),
            "max_feasible_segments": max_feasible,
            "source_words": word_count(doc["source"]),
            "segment_source_words": [
                s["source_words"] for s in segments
            ],
        }

        per_doc_stats.append(stat)

        print(
            f"[{idx+1:3d}/170] {doc_id} "
            f"target={target} actual={actual} "
            f"groups={len(groups)} max={max_feasible}",
            flush=True,
        )

    output_tmp = OUTPUT.with_suffix(".jsonl.tmp")
    stats_tmp = STATS.with_suffix(".json.tmp")

    with output_tmp.open("w", encoding="utf-8") as f:
        for record in results:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    summary = {
        "documents": len(results),
        "target_segments": sum(
            x["target_segments"] for x in per_doc_stats
        ),
        "actual_segments": sum(
            x["actual_segments"] for x in per_doc_stats
        ),
        "total_shortage": sum(
            x["shortage"] for x in per_doc_stats
        ),
        "documents_with_shortage": sum(
            x["shortage"] > 0 for x in per_doc_stats
        ),
        "per_document": per_doc_stats,
    }

    with stats_tmp.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    os.replace(output_tmp, OUTPUT)
    os.replace(stats_tmp, STATS)

    print("\n===== RECONSTRUCTION COMPLETE =====")
    print("Documents:", summary["documents"])
    print("Target segments:", summary["target_segments"])
    print("Actual segments:", summary["actual_segments"])
    print("Total shortage:", summary["total_shortage"])
    print(
        "Documents with shortage:",
        summary["documents_with_shortage"]
    )
    print("Output:", OUTPUT)
    print("Stats:", STATS)

    print("\n===== SHORTAGE DETAILS =====")
    for stat in per_doc_stats:
        if stat["shortage"]:
            print(
                f"{stat['doc_id']} "
                f"target={stat['target_segments']} "
                f"actual={stat['actual_segments']} "
                f"shortage={stat['shortage']}"
            )


if __name__ == "__main__":
    main()
