import os

# This is to avoid threading issues with faiss in Apple Silicon machines
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from tqdm import tqdm
from utils import load_corpus_and_queries, save_results


def encode(
    model: SentenceTransformer,
    texts: list[str],
    normalize: bool = True,
) -> np.ndarray:
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
    if normalize:
        faiss.normalize_L2(embeddings)
    return embeddings


def main():
    queries, corpus_ids, corpus_texts = load_corpus_and_queries()

    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Encoding corpus...")
    corpus_embeddings = encode(model, corpus_texts)

    print("Building FAISS index...")
    index = faiss.IndexFlatIP(corpus_embeddings.shape[1])
    index.add(corpus_embeddings)

    print("Encoding queries...")
    query_ids = list(queries.keys())
    query_texts = [queries[id] for id in query_ids]
    query_embeddings = encode(model, query_texts)

    print("Retrieving...")
    results: dict[str, dict[str, float]] = {}
    for i, query_id in tqdm(enumerate(query_ids), total=len(query_ids)):
        scores, indices = index.search(query_embeddings[i : i + 1], k=100)
        results[query_id] = {
            corpus_ids[idx]: float(scores[0][j]) for j, idx in enumerate(indices[0])
        }

    save_results(results, "dense_results.json")


if __name__ == "__main__":
    main()
