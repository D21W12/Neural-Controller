import json
import faiss
import torch
import datasets
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict
from transformers import AutoTokenizer, AutoModel

MODEL2PATH = {
    "e5": "intfloat/e5-base-v2",
    "bge": "BAAI/bge-large-en-v1.5",
}

MODEL2POOLING = {
    "e5": "mean",
    "bge": "cls",
}


def load_model(model_path: str, use_fp16: bool = False, device=None):
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)

    model.eval()
    if device is not None:
        model = model.to(device)
    else:
        model = model.cuda()
    if use_fp16:
        model = model.half()

    return model, tokenizer


def pooling(
        pooler_output,
        last_hidden_state,
        attention_mask=None,
        pooling_method="mean"
):
    if pooling_method == "mean":
        last_hidden = last_hidden_state.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    elif pooling_method == "cls":
        return last_hidden_state[:, 0]
    elif pooling_method == "pooler":
        return pooler_output
    else:
        raise NotImplementedError("Pooling method not implemented!")


def load_corpus(corpus_path: str):
    corpus = datasets.load_dataset(
        'json',
        data_files=corpus_path,
        split="train",
        num_proc=4
    )
    return corpus


def load_docs(corpus, doc_idxs, id2idx=None):
    """
    Load documents by index or by id.
    doc_idxs: list of int (corpus position) or str (external doc id like '46967975-0012').
    id2idx: optional dict mapping doc id -> corpus position. Required when doc_idxs are strings.
    """
    # Handle string ids (e.g. from LuceneImpactSearcher returning external docids)
    if doc_idxs and isinstance(doc_idxs[0], str):
        if id2idx is None:
            raise ValueError("doc_idxs are strings (external ids) but id2idx mapping not provided")
        doc_idxs = [id2idx.get(i) for i in doc_idxs]
        doc_idxs = [x for x in doc_idxs if x is not None]
    else:
        doc_idxs = [int(i) for i in doc_idxs]

    # pandas DataFrame: select rows by position
    if hasattr(corpus, "iloc"):
        return corpus.iloc[doc_idxs]

    # HuggingFace Dataset or list-like
    if isinstance(corpus, list):
        return [corpus[i] for i in doc_idxs]

    # dict keyed by integer ids
    if isinstance(corpus, dict):
        return [corpus[i] for i in doc_idxs]

    # Fallback: try positional access
    return [corpus[int(i)] for i in doc_idxs]


def _id2idx_cache_path(corpus_path: str) -> Path:
    """Path to cached id->index mapping in the corpus directory (same basename, .json)."""
    p = Path(corpus_path)
    return p.parent / f"id2idx_{p.stem}.json"


def load_or_build_id2idx(corpus, corpus_path: str, desc: str = "Corpus id mapping") -> Dict[str, int]:
    """
    Build mapping from passage id (string) to corpus index. On first run, save to
    corpus_dir/id2idx_{corpus_stem}.json; on subsequent runs load from that file.
    """
    cache_path = _id2idx_cache_path(corpus_path)
    if cache_path.exists():
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                id2idx = json.load(f)
            # JSON keys are always str; values may be int or become int
            id2idx = {k: int(v) for k, v in id2idx.items()}
            print(f"Loaded id->index mapping from cache: {cache_path} ({len(id2idx):,} documents)")
            return id2idx
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            print(f"Cache read failed ({e}); rebuilding id->index mapping...")
    id2idx = {}
    n = len(corpus)
    for idx in tqdm(range(n), desc=desc, disable=n < 10000):
        doc = corpus[idx]
        doc_id = doc.get('id') or doc.get('passage_id') or doc.get('doc_id')
        if doc_id is not None:
            id2idx[str(doc_id)] = idx
    try:
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(id2idx, f)
        print(f"Built and saved id mapping for {len(id2idx):,} documents to {cache_path}")
    except OSError as e:
        print(f"Built id mapping for {len(id2idx):,} documents (could not save cache: {e})")
    return id2idx


class Encoder:
    def __init__(self, model_name, model_path, pooling_method, max_length, use_fp16, device=None):
        self.model_name = model_name
        self.model_path = model_path
        self.pooling_method = pooling_method
        self.max_length = max_length
        self.use_fp16 = use_fp16
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model, self.tokenizer = load_model(
            model_path=self.model_path,
            use_fp16=self.use_fp16,
            device=self.device
        )
        self.model.eval()

    @torch.no_grad()
    def encode(self, query_list: List[str], is_query=True) -> np.ndarray:
        name = self.model_name.lower()

        if isinstance(query_list, str):
            query_list = [query_list]

        if "e5" in name:
            if is_query:
                query_list = [f"query: {query}" for query in query_list]
            else:
                query_list = [f"passage: {query}" for query in query_list]
        if "bge" in name:
            if is_query:
                query_list = [f"Represent this sentence for searching relevant passages: {query}" for query in
                              query_list]
        # DPR/Contriever: no prefixes

        inputs = self.tokenizer(
            query_list,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # ----- forward + pooling -----
        model_cls = type(self.model).__name__

        if "t5" in model_cls.lower():
            # T5-based retrieval model: take first token of decoder output
            decoder_input_ids = torch.zeros(
                (inputs['input_ids'].shape[0], 1), dtype=torch.long
            ).to(inputs['input_ids'].device)
            output = self.model(**inputs, decoder_input_ids=decoder_input_ids, return_dict=True)
            query_emb = output.last_hidden_state[:, 0, :]

        elif "reasonir" in model_cls.lower() or "reasonir" in name:
            output = self.model(**inputs, return_dict=True)
            query_emb = pooling(
                None,
                output.last_hidden_state,
                inputs['attention_mask'],
                self.pooling_method
            )
            query_emb = torch.nn.functional.normalize(query_emb, dim=-1)

        else:
            output = self.model(**inputs, return_dict=True)
            query_emb = pooling(
                output.pooler_output,
                output.last_hidden_state,
                inputs['attention_mask'],
                self.pooling_method
            )
            query_emb = torch.nn.functional.normalize(query_emb, dim=-1)

        query_emb = query_emb.detach().cpu().numpy()
        query_emb = query_emb.astype(np.float32, order="C")

        del inputs, output
        torch.cuda.empty_cache()

        return query_emb


class BaseRetriever:
    def __init__(self,
                 retriever_name,
                 corpus_path,
                 retrieval_topk,
                 index_dir
                 ):
        self.retriever_name = retriever_name
        self.corpus_path = corpus_path
        self.topk = retrieval_topk
        self._docid_to_doc = None
        self.index_path = f"{index_dir}/{retriever_name}_Flat.index"
        self.retrieval_model_path = MODEL2PATH[retriever_name]
        self.pooling_method = MODEL2POOLING[retriever_name]

    def _search(self, query: str, num: int = None, return_score: bool = False, qid: str = None):
        raise NotImplementedError

    def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        raise NotImplementedError

    def search(self, query: str, num: int = None, return_score: bool = False, qid: str = None):
        return self._search(query, num, return_score, qid)

    def batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        return self._batch_search(query_list, num, return_score)


def load_trec_run(trec_run_path: str) -> dict:
    """
    Load a TREC-format run file into qid -> list of (passage_id, score) in rank order.
    Format: query_id Q0 passage_id rank score run_id
    """
    run = {}
    with open(trec_run_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                qid = parts[0]
                pid = parts[2]
                try:
                    score = float(parts[4])
                except ValueError:
                    score = 0.0
                if qid not in run:
                    run[qid] = []
                run[qid].append((pid, score))
    return run

class DenseRetriever(BaseRetriever):
    def __init__(
            self,
            device,
            corpus_path,
            index_dir,
            topk,
            retrieval_use_fp16,
            retrieval_query_max_length,
            retriever_name,
            retrieval_batch_size,
    ):
        super().__init__(
            retriever_name=retriever_name,
            retrieval_topk=topk,
            corpus_path=corpus_path,
            index_dir=index_dir,
        )

        print('Loading index...')
        self.index = faiss.read_index(self.index_path)
        print("Loaded index!")

        print('Loading corpus...')
        self.corpus = load_corpus(self.corpus_path)
        print("Loaded corpus!")

        print('Loading encoder...')
        self.encoder = Encoder(
            model_name=retriever_name,
            model_path=self.retrieval_model_path,
            pooling_method=self.pooling_method,
            max_length=retrieval_query_max_length,
            use_fp16=retrieval_use_fp16,
            device=device
        )
        print("Loaded encoder!")

        self.topk = topk
        self.batch_size = retrieval_batch_size

    def _search(self, query: str, num: int = None, return_score: bool = False, qid: str = None):
        if num is None:
            num = self.topk
        query_emb = self.encoder.encode(query)
        scores, idxs = self.index.search(query_emb, k=num)
        idxs = idxs[0].tolist()
        scores = scores[0].tolist()

        results = load_docs(self.corpus, idxs)
        return (results, scores) if return_score else results


    def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        if isinstance(query_list, str):
            query_list = [query_list]
        if num is None:
            num = self.topk

        results = []
        scores = []
        for start_idx in tqdm(range(0, len(query_list), self.batch_size), desc='Retrieval process: '):
            query_batch = query_list[start_idx:start_idx + self.batch_size]
            batch_emb = self.encoder.encode(query_batch)
            batch_scores, batch_idxs = self.index.search(batch_emb, k=num)
            batch_scores = batch_scores.tolist()
            batch_idxs = batch_idxs.tolist()

            # load_docs is not vectorized, but is a python list approach
            flat_idxs = sum(batch_idxs, [])
            batch_results = load_docs(self.corpus, flat_idxs)
            # chunk them back
            batch_results = [batch_results[i * num: (i + 1) * num] for i in range(len(batch_idxs))]

            results.extend(batch_results)
            scores.extend(batch_scores)

            del batch_emb, batch_scores, batch_idxs, query_batch, flat_idxs, batch_results
            torch.cuda.empty_cache()

        if return_score:
            return results, scores
        else:
            return results


class DummyRetriever:

    def retrieve(self, query: str, k: int):
        return [{"contents": "Blank"} for _ in range(k)]


if __name__=="__main__":
    print("Constructing retriever")
    retriever = DenseRetriever(
        device="cpu",
        corpus_path="/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/Neural-Controller/data/corpus/partial.json",
        index_dir="/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/Neural-Controller/data/index/bge/",
        topk=50,
        retrieval_use_fp16=True,
        retriever_name="bge",
        retrieval_batch_size=1,
        retrieval_query_max_length=512,
    )
    results = retriever.search("Radboud University")
    print(results)
