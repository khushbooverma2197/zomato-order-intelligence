"""Help-centre retrieval: dense (Chroma, cosine), BM25, hybrid RRF and cross-encoder re-ranking."""
import json
import os
import re
from functools import lru_cache

import numpy as np

from src.common import DATA, ROOT

CHROMA_DIR = ROOT / "chroma_store"
COLLECTION = "zomato_policies"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
TOP_N = 10


def load_corpus():
    docs = json.loads((DATA / "help_center.json").read_text(encoding="utf-8"))
    for d in docs:
        d["indexed"] = f"{d['doc_id']}: {d['text']}"
        d["category"] = d["doc_id"].split("-")[1]
    return docs


def tokenize(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())


class Embedder:
    """TF-IDF cosine stand-in by default; ZOMATO_EMBED=minilm uses all-MiniLM-L6-v2 (normalised) if it can be loaded."""

    def __init__(self, corpus_texts):
        self.kind = "sentence-transformers/all-MiniLM-L6-v2"
        try:
            if os.environ.get("ZOMATO_EMBED", "tfidf").lower() != "minilm":
                raise RuntimeError("TF-IDF selected (default; set ZOMATO_EMBED=minilm for the sentence-embedding model)")
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(EMBED_MODEL, device="cpu")
        except Exception as exc:
            from sklearn.feature_extraction.text import TfidfVectorizer
            if os.environ.get("ZOMATO_EMBED", "tfidf").lower() == "minilm":
                print(f"[retrieval] embedding model unavailable ({exc}); using TF-IDF stand-in")
            self.kind = "TF-IDF (dense stand-in)"
            self.model = TfidfVectorizer(token_pattern=r"[a-z0-9]+", lowercase=True, stop_words="english",
                                         sublinear_tf=True).fit(corpus_texts)

    def encode(self, texts):
        if self.kind.startswith("TF-IDF"):
            v = self.model.transform(texts).toarray()
            n = np.linalg.norm(v, axis=1, keepdims=True)
            return (v / np.where(n == 0, 1, n)).astype(np.float32)
        return self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


def build_index(verbose: bool = True):
    """(Re)create the persisted cosine Chroma collection from help_center.json."""
    import chromadb
    docs = load_corpus()
    emb = Embedder([d["indexed"] for d in docs])
    vecs = emb.encode([d["indexed"] for d in docs])
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine", "embedder": emb.kind})
    col.add(ids=[d["doc_id"] for d in docs], embeddings=vecs.tolist(), documents=[d["indexed"] for d in docs],
            metadatas=[{"category": d["category"]} for d in docs])
    if verbose:
        print(f"chroma collection '{COLLECTION}' built: count={col.count()} dim={vecs.shape[1]} embedder={emb.kind}")
    return col, emb, vecs


class Retriever:
    def __init__(self):
        import chromadb
        from rank_bm25 import BM25Okapi
        self.docs = load_corpus()
        self.ids = [d["doc_id"] for d in self.docs]
        self.text = {d["doc_id"]: d["text"] for d in self.docs}
        self.indexed = {d["doc_id"]: d["indexed"] for d in self.docs}
        self.embedder = Embedder([d["indexed"] for d in self.docs])
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        try:
            self.col = client.get_collection(COLLECTION)
            if self.col.count() != len(self.docs):
                raise ValueError("stale collection")
        except Exception:
            self.col, _, _ = build_index(verbose=False)
        self.bm25 = BM25Okapi([tokenize(d["indexed"]) for d in self.docs])
        self._ce = None
        self.reranker_name = None

    # (a) dense: list of (doc_id, cosine similarity = 1 - distance); zero-similarity docs are not retrieved (their order would be arbitrary)
    def dense(self, query, k=TOP_N, where=None):
        q = self.embedder.encode([query])
        r = self.col.query(query_embeddings=q.tolist(), n_results=k, where=where)
        return [(i, 1 - d) for i, d in zip(r["ids"][0], r["distances"][0]) if 1 - d > 1e-9]

    def top_similarity(self, query) -> float:
        hits = self.dense(query, 1)
        return hits[0][1] if hits else 0.0

    # (b) BM25 over letter/digit tokens, positive scores only
    def bm25_search(self, query, k=TOP_N):
        s = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(s)), key=lambda j: (-s[j], j))
        return [(self.ids[j], float(s[j])) for j in order if s[j] > 0][:k]

    # (c) reciprocal rank fusion of the two top-10 lists
    def hybrid(self, query, k=TOP_N):
        score = {}
        for ranking in (self.dense(query, TOP_N), self.bm25_search(query, TOP_N)):
            for rank, (doc_id, _) in enumerate(ranking, start=1):
                score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(score.items(), key=lambda t: (-t[1], t[0]))[:k]

    def _cross_encoder(self):
        if self._ce is None:
            try:
                if os.environ.get("ZOMATO_RERANK", "0") != "1":
                    raise RuntimeError("cross-encoder disabled (default; set ZOMATO_RERANK=1)")
                from sentence_transformers import CrossEncoder
                self._ce = CrossEncoder(RERANK_MODEL, device="cpu")
                self.reranker_name = RERANK_MODEL
            except Exception as exc:
                if os.environ.get("ZOMATO_RERANK", "0") == "1":
                    print(f"[retrieval] cross-encoder unavailable ({exc}); re-ranked list = hybrid list")
                self._ce = False
                self.reranker_name = "unavailable (row d = row c)"
        return self._ce

    # (d) hybrid top-10 re-ordered by a cross-encoder
    def rerank(self, query, k=TOP_N):
        cand = self.hybrid(query, TOP_N)
        ce = self._cross_encoder()
        if not ce:
            return cand[:k]
        scores = ce.predict([(query, self.indexed[d]) for d, _ in cand])
        return sorted(zip([d for d, _ in cand], map(float, scores)), key=lambda t: -t[1])[:k]

    def search(self, query, method="hybrid", k=TOP_N):
        return {"dense": self.dense, "bm25": self.bm25_search, "hybrid": self.hybrid, "rerank": self.rerank}[method](query, k)


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()
