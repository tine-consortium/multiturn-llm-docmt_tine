import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path("data/en-cy/vecalign_full")
SENTENCES = BASE / "sentences.jsonl"
ALIGN_DIR = BASE / "alignments"
GROUPS = BASE / "aligned_groups.jsonl"

ALIGN_DIR.mkdir(parents=True, exist_ok=True)

docs = [
    json.loads(line)
    for line in SENTENCES.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

assert len(docs) == 170

pattern = re.compile(
    r"^\[([0-9,\s]*)\]:\[([0-9,\s]*)\]:(-?[\d.eE+]+)$"
)

env = os.environ.copy()
env["PYTHONPATH"] = str(Path("tools/vecalign").resolve())

def parse_indices(text):
    if not text.strip():
        return []
    return [int(x.strip()) for x in text.split(",")]

def parse_alignment(output, doc):
    groups = []
    used_en = []
    used_cy = []

    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue

        match = pattern.fullmatch(line)
        if not match:
            raise ValueError(
                f"{doc['doc_id']}: unexpected output: {line}"
            )

        en_ids = parse_indices(match.group(1))
        cy_ids = parse_indices(match.group(2))
        cost = float(match.group(3))

        en_sents = [
            doc["en_sentences"][i] for i in en_ids
        ]
        cy_sents = [
            doc["cy_sentences"][i] for i in cy_ids
        ]

        groups.append({
            "en_indices": en_ids,
            "cy_indices": cy_ids,
            "source": " ".join(en_sents),
            "reference": " ".join(cy_sents),
            "alignment_cost": cost,
        })

        used_en.extend(en_ids)
        used_cy.extend(cy_ids)

    expected_en = list(range(len(doc["en_sentences"])))
    expected_cy = list(range(len(doc["cy_sentences"])))

    if sorted(used_en) != expected_en:
        raise ValueError(
            f"{doc['doc_id']}: English coverage mismatch"
        )

    if sorted(used_cy) != expected_cy:
        raise ValueError(
            f"{doc['doc_id']}: Welsh coverage mismatch"
        )

    return groups

all_records = []
total_groups = 0

with tempfile.TemporaryDirectory() as temp:
    temp = Path(temp)

    for i, doc in enumerate(docs):
        doc_id = doc["doc_id"]

        en_path = temp / f"{doc_id}.en"
        cy_path = temp / f"{doc_id}.cy"

        en_path.write_text(
            "\n".join(doc["en_sentences"]) + "\n",
            encoding="utf-8",
        )
        cy_path.write_text(
            "\n".join(doc["cy_sentences"]) + "\n",
            encoding="utf-8",
        )

        cmd = [
            sys.executable,
            "-m", "vecalign.vecalign",
            "--src", str(en_path),
            "--tgt", str(cy_path),
            "--src_embed",
            str(BASE / "overlaps.en"),
            str(BASE / "overlaps.en.emb"),
            "--tgt_embed",
            str(BASE / "overlaps.cy"),
            str(BASE / "overlaps.cy.emb"),
            "--alignment_max_size", "4",
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"Vecalign failed for {doc_id}\n"
                f"{result.stderr[-3000:]}"
            )

        groups = parse_alignment(result.stdout, doc)

        align_path = ALIGN_DIR / f"{doc_id}.align"
        align_path.write_text(
            result.stdout,
            encoding="utf-8",
        )

        record = {
            "doc_id": doc_id,
            "row_id": doc["row_id"],
            "num_en_sentences": len(doc["en_sentences"]),
            "num_cy_sentences": len(doc["cy_sentences"]),
            "num_aligned_groups": len(groups),
            "aligned_groups": groups,
        }

        all_records.append(record)
        total_groups += len(groups)

        print(
            f"[{i+1:3d}/170] {doc_id} | "
            f"EN={len(doc['en_sentences'])} "
            f"CY={len(doc['cy_sentences'])} "
            f"groups={len(groups)}",
            flush=True,
        )

tmp_groups = BASE / "aligned_groups.jsonl.tmp"

with tmp_groups.open("w", encoding="utf-8") as f:
    for record in all_records:
        f.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

tmp_groups.replace(GROUPS)

print("\n===== VECALIGN COMPLETE =====")
print("Documents:", len(all_records))
print("Total aligned groups:", total_groups)
print("Output:", GROUPS)
print("Alignment directory:", ALIGN_DIR)
