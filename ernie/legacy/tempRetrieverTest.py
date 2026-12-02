"""End-to-end smoke test: builds a tiny corpus + FAISS Flat index, then runs the retriever.

Usage:
    uv run tempRetrieverTest.py                 # fast: Qwen3-Embedding-0.6B
    uv run tempRetrieverTest.py --model 4b      # the real Qwen3-Embedding-4B
"""
import argparse
import json
import os
import tempfile

import faiss

from ernie.legacy.retriever import MODEL_PATH, Qwen3DenseRetriever, RetrieverConfig

DOCS = [
    {"id": "0", "contents": "Paris is the capital and most populous city of France."},
    {"id": "1", "contents": "Dune is a 1965 science fiction novel by American author Frank Herbert."},
    {"id": "2", "contents": "The mitochondrion is the organelle that produces most of the cell's ATP."},
    {"id": "3", "contents": "Python is a high-level programming language created by Guido van Rossum."},
    {"id": "4", "contents": "Mount Everest is Earth's highest mountain above sea level."},
]
# (query, id of the doc that should rank first)
CASES = [
    ("who wrote the novel Dune?", "1"),
    ("which organelle makes ATP?", "2"),
    ("what is the tallest mountain in the world?", "4"),
    ("capital of France", "0"),
]

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["0.6b", "4b"], default="0.6b")
args = parser.parse_args()
model_path = MODEL_PATH if args.model == "4b" else "Qwen/Qwen3-Embedding-0.6B"

with tempfile.TemporaryDirectory() as tmp:
    corpus_path = os.path.join(tmp, "corpus.jsonl")
    index_path = os.path.join(tmp, "test_Flat.index")
    with open(corpus_path, "w") as f:
        f.writelines(json.dumps(d) + "\n" for d in DOCS)

    # Build a placeholder retriever pieces by hand: encode docs, write a Flat inner-product index.
    # (The retriever itself needs an index at construction, so build the encoder first.)
    from ernie.legacy.retriever import Qwen3Encoder, get_device

    enc = Qwen3Encoder(model_path, get_device(), max_length=512, use_fp16=True, task="")
    doc_emb = enc.encode([d["contents"] for d in DOCS], is_query=False)
    index = faiss.IndexFlatIP(doc_emb.shape[1])
    index.add(doc_emb)
    faiss.write_index(index, index_path)
    del enc  # free GPU memory before the retriever loads its own copy

    retriever = Qwen3DenseRetriever(
        RetrieverConfig(index_path=index_path, corpus_path=corpus_path, model_path=model_path, topk=3)
    )

    # single search
    for q, expected in CASES:
        hits = retriever.search(q)
        assert len(hits) == 3 and [h["rank"] for h in hits] == [1, 2, 3], "bad ranks/length"
        assert hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"], "scores not sorted"
        status = "OK " if hits[0]["id"] == expected else "MISS"
        print(f"[{status}] {q!r} -> top: {hits[0]['id']} ({hits[0]['score']:.3f})  expected: {expected}")

    # batch search must agree with single search
    batch = retriever.batch_search([q for q, _ in CASES])
    assert [b[0]["id"] for b in batch] == [retriever.search(q)[0]["id"] for q, _ in CASES]

    # asking for more results than docs exist: -1 padding must be skipped, not crash
    assert len(retriever.search("anything", num=10)) == len(DOCS)

print("All checks passed.")