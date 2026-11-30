import os
import sys
from dataclasses import dataclass
from typing import List, Optional
import datasets
import faiss
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)

MODEL_PATH = "Qwen/Qwen3-Embedding-4B"
QUERY_TASK = "Given a web search query, retrieve relevant passages that answer the query"


@dataclass
class RetrieverConfig:
    index_path: str
    corpus_path: str
    topk: int = 50
    max_length: int = 512
    batch_size: int = 64
    use_fp16: bool = True
    faiss_gpu: bool = False
    device: Optional[str] = None
    model_path: str = MODEL_PATH
    task: str = QUERY_TASK


def get_device(device: Optional[str] = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_corpus(corpus_path: str):
    dir = os.path.dirname(corpus_path)
    stem = os.path.splitext(os.path.basename(corpus_path))[0]
    for cache in (os.path.join(dir, f"arrow_cache_{stem}"), os.path.join(dir, "arrow_cache")):
        if os.path.isdir(cache):
            print(f"Loading corpus from Arrow cache: {cache}")
            return datasets.load_from_disk(cache)
    print("Loading corpus from JSONL.")
    return datasets.load_dataset("json", data_files=corpus_path, split="train")


class Qwen3Encoder:
    def __init__(self, model_path: str, device: torch.device, max_length: int, use_fp16: bool, task: str):
        self.device = device
        self.max_length = max_length
        self.task = task
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
        self.model = AutoModel.from_pretrained(model_path, dtype=torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32, device_map={"": str(device)}).eval()

    @torch.no_grad()
    def encode(self, queries: List[str] | str, is_query: bool = True) -> np.ndarray:
        if isinstance(queries, str):
            queries = [queries]
        if is_query:
            queries = [f"Instruct: {self.task}\nQuery:{q}" for q in queries]
        inputs = self.tokenizer(queries, max_length=self.max_length, padding=True, truncation=True, return_tensors="pt").to(self.device)
        hidden = self.model(**inputs).last_hidden_state[:, -1]
        emb = torch.nn.functional.normalize(hidden, dim=-1)
        return emb.float().cpu().numpy().astype(np.float32, order="C")


class Qwen3DenseRetriever:
    def __init__(self, config: RetrieverConfig):
        self.config = config
        self.device = get_device(config.device)

        print("Loading index ...")
        self.index = faiss.read_index(config.index_path, faiss.IO_FLAG_MMAP)
        if config.faiss_gpu and torch.cuda.is_available() and hasattr(faiss, "StandardGpuResources"):
            opts = faiss.GpuClonerOptions()
            opts.useFloat16 = True
            self.index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), self.device.index or 0, self.index, opts)

        print("Loading corpus ...")
        self.corpus = load_corpus(config.corpus_path)
        self.encoder = Qwen3Encoder(config.model_path, self.device, config.max_length, config.use_fp16, config.task)

    def _fetch(self, idxs: List[int], scores: List[float]) -> List[dict]:
        pairs = [(i, s) for i, s in zip(idxs, scores) if i >= 0]
        if not pairs:
            return []
        ids, scs = zip(*pairs)
        docs = [dict(d) for d in self.corpus.select(list(ids))]
        for rank, (doc, s) in enumerate(zip(docs, scs), 1):
            doc["score"], doc["rank"] = float(s), rank
        return docs

    def search(self, query: str, num: Optional[int] = None) -> List[dict]:
        return self.batch_search([query], num)[0]

    def batch_search(self, queries: List[str], num: Optional[str] = None) -> List[List[dict]]:
        num = num or self.config.topk
        results = []
        bs = self.config.batch_size
        for start in tqdm(range(0, len(queries), bs), desc="Retrieval", disable=len(queries) <= bs):
            emb = self.encoder.encode(queries[start:start + bs])
            scores, idxs = self.index.search(emb, k=num)
            results += [self._fetch(i.tolist(), s.tolist()) for i, s in zip(idxs, scores)]
        return results

    def retrieve(self, query: str, k: int):
        emb = self.encoder.encode(query)
        scores, indices = self.index.search(emb, k=k)
        return [self._fetch(i.tolist(), s.tolist()) for i, s in zip(indices, scores)]


class DummyRetriever:

    def retrieve(self, query: str, k: int):
        return [{"contents": "Blank"} for _ in range(k)]


if __name__ == "__main__":
    retriever = Qwen3DenseRetriever(RetrieverConfig(index_path="...", corpus_path="..."))
    for doc in retriever.search("...", num=3):
        print(doc["rank"], round(doc["score"], 4), str(doc.get("contents", doc))[:100])
