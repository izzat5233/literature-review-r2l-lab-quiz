from beir.datasets.data_loader import GenericDataLoader
import json
import os


def load_corpus_and_queries() -> tuple[dict[str, str], list[str], list[str]]:
    data_path = os.path.join(os.path.dirname(__file__), "datasets", "scifact")
    corpus, queries, _ = GenericDataLoader(data_folder=data_path).load(split="test")
    print(f"Loaded {len(corpus)} documents and {len(queries)} queries")

    corpus_ids = list(corpus.keys())
    corpus_texts = [
        corpus[id].get("title", "") + " " + corpus[id].get("text", "")
        for id in corpus_ids
    ]
    return queries, corpus_ids, corpus_texts


def save_results(results: dict[str, dict[str, float]], filename: str):
    output_path = os.path.join(os.path.dirname(__file__), "results", filename)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")
