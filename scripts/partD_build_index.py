"""Part D task 2: rebuild the persisted cosine ChromaDB collection of help-centre policies.

Run: PYTHONPATH=. python scripts/partD_build_index.py
"""
from src.retrieval import build_index, get_retriever


def main():
    col, emb, vecs = build_index()
    print(f"collection count = {col.count()}; embedding dim = {vecs.shape[1]}")
    r = get_retriever()
    res = r.dense("I want my money back for a cancelled order", k=5, where={"category": "RF"})
    print("metadata-filtered query (category == 'RF'):", [(d, round(s, 4)) for d, s in res])


if __name__ == "__main__":
    main()
