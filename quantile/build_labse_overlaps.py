import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

BASE = Path("data/en-cy/vecalign_full")
SENTENCES = BASE / "sentences.jsonl"
MAX_OVERLAP = 4
BATCH_SIZE = 64

sys.path.insert(0, str(Path("tools/vecalign").resolve()))

from vecalign.dp_utils import yield_overlaps

docs = [
    json.loads(line)
    for line in SENTENCES.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

assert len(docs) == 170, f"Expected 170 documents, got {len(docs)}"

print("Loading LaBSE...", flush=True)

model = SentenceTransformer(
    "sentence-transformers/LaBSE",
    local_files_only=True,
)

for lang, field in [
    ("en", "en_sentences"),
    ("cy", "cy_sentences"),
]:
    print(f"\n===== {lang.upper()} =====", flush=True)

    unique = {}

    for doc in docs:
        sentences = doc[field]

        for overlap in yield_overlaps(sentences, MAX_OVERLAP):
            overlap = overlap.strip()

            if overlap:
                unique.setdefault(overlap, None)

    texts = list(unique)

    print("Unique overlaps:", len(texts), flush=True)

    if not texts:
        raise ValueError(f"No overlaps generated for {lang}")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    assert embeddings.shape == (len(texts), 768)

    text_path = BASE / f"overlaps.{lang}"
    emb_path = BASE / f"overlaps.{lang}.emb"

    tmp_text = BASE / f"overlaps.{lang}.tmp"
    tmp_emb = BASE / f"overlaps.{lang}.emb.tmp"

    with tmp_text.open("w", encoding="utf-8") as f:
        for text in texts:
            if "\n" in text or "\r" in text:
                raise ValueError(
                    f"Overlap contains newline: {text[:100]!r}"
                )
            f.write(text + "\n")

    embeddings.tofile(tmp_emb)

    tmp_text.replace(text_path)
    tmp_emb.replace(emb_path)

    print("Embedding shape:", embeddings.shape)
    print("Saved:", text_path)
    print("Saved:", emb_path)

print("\n===== OVERLAP EMBEDDINGS COMPLETE =====")
