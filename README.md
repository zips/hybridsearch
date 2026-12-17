# hybridsearch

[![CI](https://github.com/zips/hybridsearch/actions/workflows/ci.yml/badge.svg)](https://github.com/zips/hybridsearch/actions/workflows/ci.yml)

Hybrid search for RAG in pure Kotlin: BM25 keyword ranking plus embedding similarity, merged with reciprocal rank fusion.

Embedding search finds answers that are worded differently from the question, but it blurs exact terms: an error code, a product name, a person. Keyword search is the opposite. Running both and fusing the rankings is what most production retrieval does, and hybridsearch packs it into one Kotlin file with no dependencies, so it also runs on Android for retrieval on the device.

```kotlin
val index = HybridIndex(dimensions = 384, tokenizer = HybridIndex::englishTokens)

index.add("reset", "How to change a forgotten password", embed("How to change a forgotten password"))
index.add("e1234", "Printer shows E1234: paper jam in tray 2", embed("Printer shows E1234: paper jam in tray 2"))

index.search("I can't log in", embed("I can't log in"))   // finds "reset": no shared words, close in meaning
index.search("E1234", embed("E1234"))                     // finds "e1234": an exact code, ranked first by BM25
```

`embed` is whatever embedding model you already use. hybridsearch only stores and compares the vectors.

## Install

Copy `src/main/kotlin/io/github/zips/hybridsearch/HybridIndex.kt` into your project. It uses only the Kotlin standard library.

To run the tests you need `kotlinc` (2.0 or later) and Java 17 or later:

```bash
git clone https://github.com/zips/hybridsearch && cd hybridsearch
sh test.sh
```

## Use

```kotlin
val index = HybridIndex(dimensions = 768)        // 0 for a keyword-only index

index.add(id, text, vector)                      // vector is optional per document
index.add(id, newText, newVector)                // same id replaces the document
index.remove(id)

val hits: List<Hit> = index.search(
    query = "reset my password",                 // null to skip keyword search
    vector = queryEmbedding,                     // null to skip vector search
    limit = 5,
)
for (hit in hits) println("${hit.id} ${hit.score} keyword=${hit.keywordRank} vector=${hit.vectorRank}")
```

Each `Hit` tells you where the document ranked in each list, which helps when you tune the search.

You can also run each half alone, or fuse rankings that came from somewhere else:

```kotlin
index.keywordSearch("printer jams", limit = 20)  // List<Pair<id, BM25 score>>
index.vectorSearch(queryEmbedding, limit = 20)   // List<Pair<id, cosine similarity>>
HybridIndex.fuse(elasticResults, pineconeResults) // reciprocal rank fusion of any two rankings
```

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `dimensions` | 0 | Length of every vector; 0 means keywords only |
| `tokenizer` | `defaultTokens` | How text becomes terms. `englishTokens` also drops common English words |
| `k1`, `b` | 1.2, 0.75 | BM25 parameters, the Lucene and Elasticsearch defaults |
| `limit` | 10 | Results returned by `search` |
| `candidates` | 50 | Results taken from each list before fusing |
| `rrfK` | 60 | Fusion constant from the original reciprocal rank fusion paper |
| `keywordWeight`, `vectorWeight` | 1.0 | Weight of each list in the fusion; 0 turns one off |

## How it ranks

- **Keywords:** BM25 with the Lucene formula, `idf = ln(1 + (N - n + 0.5) / (n + 0.5))`. Text is lowercased and split on anything that is not a letter or digit, in any script. The tests check the scores against values worked out separately from the formula.
- **Vectors:** cosine similarity against every stored vector.
- **Fusion:** each document gets `weight / (60 + rank)` for each list it appears in, summed. Fusion uses ranks, not raw scores, so BM25 scores and cosine similarities never have to be put on the same scale.

**Use `englishTokens` for English text.** Fusion only sees ranks, so a document that matched a query on a word like "in" still takes a top keyword rank. The tests include exactly that case: with the plain tokenizer, "I can't log in" ranks a sign-in article and a printer article above the password article; with `englishTokens`, which drops the 33 stopwords Lucene's English analyzer drops, the password article comes first.

## Limits

- Everything is in memory, and vector search compares the query with every stored vector. That is fast up to tens of thousands of documents. Beyond that, use a vector database with an approximate index.
- No stemming: "printer" and "printers" are different terms. Pass your own `tokenizer` to add it.
- Nothing is saved to disk; rebuild the index at start-up from your own storage.
- `add` and `remove` are not thread-safe; searching from many threads at once is fine while nothing is being added.

MIT licensed.
