from rank_bm25 import BM25Okapi
from tqdm import tqdm
from utils import load_corpus_and_queries, save_results


def tokenize(text: str) -> list[str]:
    return text.lower().split()


def main():
    queries, corpus_ids, corpus_texts = load_corpus_and_queries()

    print("Preparing BM25 index...")
    bm25 = BM25Okapi(corpus_texts, tokenizer=tokenize)

    results: dict[str, dict[str, float]] = {}
    for id, text in tqdm(queries.items(), desc="Retrieving"):
        scores = bm25.get_scores(tokenize(text))
        top_k_indices = scores.argsort()[-100:][::-1]
        results[id] = {corpus_ids[idx]: float(scores[idx]) for idx in top_k_indices}

    save_results(results, "sparse_results.json")


if __name__ == "__main__":
    main()
