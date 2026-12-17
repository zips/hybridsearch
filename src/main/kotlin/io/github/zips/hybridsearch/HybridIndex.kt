package io.github.zips.hybridsearch

import kotlin.math.ln
import kotlin.math.sqrt

/**
 * One search result.
 *
 * @property id the document's id
 * @property score the fused score; higher is better
 * @property keywordRank position in the keyword (BM25) results, starting at 1, or null if it was not there
 * @property vectorRank position in the vector results, starting at 1, or null if it was not there
 */
data class Hit(val id: String, val score: Double, val keywordRank: Int?, val vectorRank: Int?)

/**
 * In-memory hybrid search: BM25 keyword ranking and cosine vector ranking,
 * combined with reciprocal rank fusion.
 *
 * Keyword search finds exact terms (names, error codes, part numbers) that
 * embeddings blur; vector search finds paraphrases that keywords miss.
 * Fusing the two rankings is the usual way to get the best of both.
 *
 * Not thread-safe for writes: guard [add] and [remove] if several threads use one index.
 *
 * @param dimensions length of every vector, or 0 for a keyword-only index
 * @param k1 BM25 term-frequency saturation (Lucene and Elasticsearch default 1.2)
 * @param b BM25 length normalisation (default 0.75)
 * @param tokenizer splits text into terms; the default lowercases and splits on anything not a letter or digit
 */
class HybridIndex(
    val dimensions: Int = 0,
    private val k1: Double = 1.2,
    private val b: Double = 0.75,
    private val tokenizer: (String) -> List<String> = ::defaultTokens,
) {
    init {
        require(dimensions >= 0) { "dimensions must not be negative" }
        require(k1 >= 0) { "k1 must not be negative" }
        require(b in 0.0..1.0) { "b must be between 0 and 1" }
    }

    private class Doc(val id: String, val termCounts: Map<String, Int>, val length: Int, val vector: FloatArray?, val norm: Float)

    private val docs = LinkedHashMap<String, Doc>()
    private val documentFrequency = HashMap<String, Int>()
    private val postings = HashMap<String, MutableSet<String>>()
    private var totalLength = 0L

    /** Number of documents in the index. */
    val size: Int get() = docs.size

    /** True if a document with this id is in the index. */
    operator fun contains(id: String): Boolean = id in docs

    /**
     * Add a document, or replace the one with the same id.
     * The vector may be left out, in which case the document is found by keywords only.
     */
    fun add(id: String, text: String, vector: FloatArray? = null) {
        if (vector != null) {
            require(dimensions > 0) { "this index was made without vectors (dimensions = 0)" }
            require(vector.size == dimensions) { "vector for $id has ${vector.size} values, expected $dimensions" }
            require(vector.all { it.isFinite() }) { "vector for $id contains NaN or infinity" }
        }
        remove(id)
        val terms = tokenizer(text)
        val counts = HashMap<String, Int>()
        for (term in terms) counts[term] = (counts[term] ?: 0) + 1
        for (term in counts.keys) {
            documentFrequency[term] = (documentFrequency[term] ?: 0) + 1
            postings.getOrPut(term) { HashSet() }.add(id)
        }
        totalLength += terms.size
        val copy = vector?.copyOf()
        docs[id] = Doc(id, counts, terms.size, copy, copy?.let { sqrt(dot(it, it)) } ?: 0f)
    }

    /** Remove a document. Returns false if there was none with this id. */
    fun remove(id: String): Boolean {
        val doc = docs.remove(id) ?: return false
        for (term in doc.termCounts.keys) {
            val left = documentFrequency.getValue(term) - 1
            if (left == 0) {
                documentFrequency.remove(term)
                postings.remove(term)
            } else {
                documentFrequency[term] = left
                postings.getValue(term).remove(id)
            }
        }
        totalLength -= doc.length
        return true
    }

    /**
     * BM25 ranking of the documents that contain at least one query term, best first.
     * Uses the Lucene formula: idf = ln(1 + (N - n + 0.5) / (n + 0.5)).
     */
    fun keywordSearch(query: String, limit: Int = 10): List<Pair<String, Double>> {
        require(limit > 0) { "limit must be positive" }
        if (docs.isEmpty()) return emptyList()
        val averageLength = totalLength.toDouble() / docs.size
        val scores = HashMap<String, Double>()
        for (term in tokenizer(query).toSet()) {
            val n = documentFrequency[term] ?: continue
            val idf = ln(1 + (docs.size - n + 0.5) / (n + 0.5))
            for (id in postings.getValue(term)) {
                val doc = docs.getValue(id)
                val tf = doc.termCounts.getValue(term).toDouble()
                val lengthNorm = if (averageLength > 0) doc.length / averageLength else 0.0
                scores[id] = (scores[id] ?: 0.0) + idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengthNorm))
            }
        }
        return top(scores, limit)
    }

    /** Cosine-similarity ranking of the documents that have a vector, best first. */
    fun vectorSearch(vector: FloatArray, limit: Int = 10): List<Pair<String, Double>> {
        require(limit > 0) { "limit must be positive" }
        require(dimensions > 0) { "this index was made without vectors (dimensions = 0)" }
        require(vector.size == dimensions) { "query vector has ${vector.size} values, expected $dimensions" }
        val queryNorm = sqrt(dot(vector, vector))
        val scores = HashMap<String, Double>()
        for (doc in docs.values) {
            val v = doc.vector ?: continue
            val scale = queryNorm * doc.norm
            scores[doc.id] = if (scale == 0f) 0.0 else (dot(vector, v) / scale).toDouble()
        }
        return top(scores, limit)
    }

    /**
     * Hybrid search. Runs keyword and vector search, then merges them with
     * reciprocal rank fusion: each document scores the sum of weight / (rrfK + rank)
     * over the lists it appears in.
     *
     * @param query text for keyword search, or null to skip it
     * @param vector embedding of the query for vector search, or null to skip it
     * @param limit how many results to return
     * @param candidates how many results to take from each list before fusing
     * @param rrfK the fusion constant; 60 is the value from the original paper
     * @param keywordWeight weight of the keyword list
     * @param vectorWeight weight of the vector list
     */
    fun search(
        query: String?,
        vector: FloatArray? = null,
        limit: Int = 10,
        candidates: Int = 50,
        rrfK: Double = 60.0,
        keywordWeight: Double = 1.0,
        vectorWeight: Double = 1.0,
    ): List<Hit> {
        require(limit > 0 && candidates > 0) { "limit and candidates must be positive" }
        require(rrfK >= 0) { "rrfK must not be negative" }
        require(keywordWeight >= 0 && vectorWeight >= 0) { "weights must not be negative" }
        require(query != null || vector != null) { "give a query, a vector or both" }
        val keyword = if (query != null && keywordWeight > 0) keywordSearch(query, candidates) else emptyList()
        val semantic = if (vector != null && vectorWeight > 0) vectorSearch(vector, candidates) else emptyList()
        return fuse(keyword, semantic, limit, rrfK, keywordWeight, vectorWeight)
    }

    companion object {
        /** Lowercase, then split on anything that is not a letter or digit, in any script. */
        fun defaultTokens(text: String): List<String> {
            val out = ArrayList<String>()
            val word = StringBuilder()
            var i = 0
            while (i < text.length) {
                val cp = text.codePointAt(i)
                if (Character.isLetterOrDigit(cp)) {
                    word.appendCodePoint(cp)
                } else if (word.isNotEmpty()) {
                    out.add(word.toString().lowercase())
                    word.setLength(0)
                }
                i += Character.charCount(cp)
            }
            if (word.isNotEmpty()) out.add(word.toString().lowercase())
            return out
        }

        /**
         * The English stopwords Lucene's EnglishAnalyzer removes by default.
         * Short words like "in" or "the" match almost everything; in rank fusion
         * such weak matches still take a rank, so removing them usually helps.
         */
        val ENGLISH_STOPWORDS: Set<String> = setOf(
            "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
            "no", "not", "of", "on", "or", "such", "that", "the", "their", "then", "there", "these",
            "they", "this", "to", "was", "will", "with",
        )

        /** [defaultTokens] without [ENGLISH_STOPWORDS]. Pass it as the tokenizer for English text. */
        fun englishTokens(text: String): List<String> = defaultTokens(text).filter { it !in ENGLISH_STOPWORDS }

        /**
         * Reciprocal rank fusion of two ranked lists (best first). Works on any
         * rankings, so you can also use it to merge results from other engines.
         */
        fun fuse(
            keyword: List<Pair<String, Double>>,
            vector: List<Pair<String, Double>>,
            limit: Int = 10,
            rrfK: Double = 60.0,
            keywordWeight: Double = 1.0,
            vectorWeight: Double = 1.0,
        ): List<Hit> {
            val keywordRank = HashMap<String, Int>()
            keyword.forEachIndexed { i, (id, _) -> keywordRank.putIfAbsent(id, i + 1) }
            val vectorRank = HashMap<String, Int>()
            vector.forEachIndexed { i, (id, _) -> vectorRank.putIfAbsent(id, i + 1) }
            val ids = LinkedHashSet<String>().apply {
                keyword.forEach { add(it.first) }
                vector.forEach { add(it.first) }
            }
            return ids.map { id ->
                val kr = keywordRank[id]
                val vr = vectorRank[id]
                val score = (kr?.let { keywordWeight / (rrfK + it) } ?: 0.0) + (vr?.let { vectorWeight / (rrfK + it) } ?: 0.0)
                Hit(id, score, kr, vr)
            }.sortedWith(compareByDescending<Hit> { it.score }.thenBy { minOf(it.keywordRank ?: Int.MAX_VALUE, it.vectorRank ?: Int.MAX_VALUE) }.thenBy { it.id })
                .take(limit)
        }

        private fun dot(a: FloatArray, b: FloatArray): Float {
            var s = 0f
            for (i in a.indices) s += a[i] * b[i]
            return s
        }

        // Highest score first; ties by id so results are the same on every run.
        private fun top(scores: Map<String, Double>, limit: Int): List<Pair<String, Double>> =
            scores.entries.sortedWith(compareByDescending<Map.Entry<String, Double>> { it.value }.thenBy { it.key })
                .take(limit).map { it.key to it.value }
    }
}
