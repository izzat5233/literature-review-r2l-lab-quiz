# Task 2: Sparse vs Dense Retrieval

Implements and compares BM25 (sparse) and sentence-transformers + FAISS (dense) retrieval on the SciFact dataset.

## Project Structure

```
├── download_data.py
├── sparse_retrieval.py
├── dense_retrieval.py 
├── evaluation.py
├── utils.py
├── requirements.txt
└── results/
    ├── sparse_results.json
    └── dense_results.json
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
# Download data first
python download_data.py

# Run retrievers
python sparse_retrieval.py
python dense_retrieval.py

# Evaluate
python evaluation.py datasets/scifact results/sparse_results.json
python evaluation.py datasets/scifact results/dense_results.json
```

## Results

| Metric     | BM25  | Dense |
| ---------- | ----- | ----- |
| NDCG@10    | 0.560 | 0.645 |
| Recall@10  | 0.686 | 0.783 |
| Recall@100 | 0.793 | 0.925 |
| MAP@10     | 0.515 | 0.596 |

## Discussion

**Winner:**

Dense retrieval wins across all metrics on SciFact.

**Why?**

SciFact is a fact-checking dataset where scientific claims need verification against paper abstracts. The challenge in this dataset is vocabulary mismatch; claims use different wording than source text.

**Example:**
Document with id 520579 has the sentence "low serum 25-hydroxyvitamin D", this should be ranked high in queries with terms like "vitamin D deficiency" (e.g. query with id 1368)

In the sparse results, the query 1368 was matched with document 520579 with a score of 21.6 (18th place).
On the other hand, in the dense results, the query 1368 was matched with document 520579 with a score of 0.47 which is the 16th place. This is better than the sparse result. because its not an exact match.

**When would BM25 win?**

BM25 performs better when queries and documents naturally share vocabulary.

The DPR paper showed BM25 outperforming dense retrieval on SQuAD; because SQuAD annotators wrote questions while looking at the answer passage, so they naturally used similar words. This created high words overlap that BM25 exploits. FEVER also favored BM25 because entity names must match exactly.

## Performance

Measured on M3 MacBook Pro, CPU only.

|                     | BM25  | Dense  |
| ------------------- | ----- | ------ |
| Indexing (one-time) | 0.45s | 19.6s  |
| Per-query latency   | ~11ms | ~1.2ms |

Dense indexing is slow because every document must pass through a transformer. But once indexed, queries are faster; FAISS dot products are highly optimized. BM25 is the opposite: fast to index, slower per-query.

I used `IndexFlatIP` which is brute-force; computes dot product with every vector. For 5K docs this is fine. For millions of documents, you'd use approximate nearest neighbor indices (HNSW, IVF) which are faster but trade off some accuracy.

BM25 uses an inverted index: a lookup table from terms to documents. When searching, it only scores documents that contain at least one query term, skipping the rest.

**Memory:**

BM25 is called "sparse" because it only stores entries for terms that appear. A document with 100 unique terms stores 100 entries, not one per vocabulary word. The inverted index maps each term to a list of (doc_id, frequency) pairs.

Dense stores a fixed-size vector for every document regardless of content. Each document is 384 floats. The representation is "dense" because every dimension has a value. Also requires loading the transformer model for encoding.

For corpora with short documents and large vocabularies, sparse is more memory efficient. For long documents where most vocabulary is used, the gap shrinks.
