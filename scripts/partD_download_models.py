"""Optional: download/warm up the free local models (Qwen2.5-0.5B-Instruct, all-MiniLM-L6-v2, ms-marco cross-encoder).

Only needed to run Part D with ZOMATO_LLM=qwen ZOMATO_EMBED=minilm ZOMATO_RERANK=1. The committed results use the
deterministic stub + TF-IDF fallbacks because huggingface.co returned 403 on the build machine.
"""
import os

os.environ.setdefault("ZOMATO_LLM", "qwen")

from src.llm import MODEL_NAME, get_llm  # noqa: E402
from src.retrieval import EMBED_MODEL, RERANK_MODEL  # noqa: E402


def main():
    from sentence_transformers import CrossEncoder, SentenceTransformer
    emb = SentenceTransformer(EMBED_MODEL, device="cpu")
    print(f"embedder {EMBED_MODEL}: dim {emb.get_sentence_embedding_dimension()}")
    ce = CrossEncoder(RERANK_MODEL, device="cpu")
    print(f"cross-encoder {RERANK_MODEL}: score {float(ce.predict([('refund', 'refund policy')])[0]):.3f}")
    llm = get_llm()
    print(f"llm {MODEL_NAME}: {'loaded' if llm else 'unavailable -> stub'}")


if __name__ == "__main__":
    main()
