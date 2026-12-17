package io.github.zips.hybridsearch

import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.system.exitProcess

// Tests, run with ./test.sh. No test framework, so the library has no dependencies at all.

private var checks = 0
private var failures = 0

private fun check(ok: Boolean, what: String) {
    checks++
    if (!ok) {
        failures++
        println("FAIL $what")
    }
}

private fun near(got: Double, want: Double, what: String) = check(abs(got - want) < 1e-9, "$what: got $got, want $want")

private inline fun <reified T : Throwable> throws(what: String, block: () -> Unit) {
    val ok = try {
        block()
        false
    } catch (e: Throwable) {
        e is T
    }
    check(ok, "throws ${T::class.simpleName}: $what")
}

private fun sample(): HybridIndex = HybridIndex().apply {
    add("a", "the cat sat on the mat")
    add("b", "the dog chased the cat")
    add("c", "error E1234 when the printer jams")
    add("d", "printer paper jams often")
}

// Expected values were computed separately in Python from the Lucene BM25 formula.
fun bm25MatchesTheFormula() {
    val index = sample()
    val cat = index.keywordSearch("cat")
    check(cat.map { it.first } == listOf("b", "a"), "cat ranking: $cat")
    near(cat[0].second, 0.7069183165975601, "cat b")
    near(cat[1].second, 0.6548752503449791, "cat a")

    val jams = index.keywordSearch("Printer JAMS!")
    check(jams.map { it.first } == listOf("d", "c"), "printer jams ranking: $jams")
    near(jams[0].second, 1.535894472032109, "printer jams d")
    near(jams[1].second, 1.3097505006899581, "printer jams c")

    val code = index.keywordSearch("E1234 printer")
    check(code.map { it.first } == listOf("c", "d"), "a rare exact term wins: $code")
    near(code[0].second, 1.7923710286651888, "E1234 printer c")

    val the = index.keywordSearch("the the the")
    check(the.map { it.first } == listOf("b", "a", "c"), "repeated query terms count once: $the")
    near(the[0].second, 0.49708544223135565, "the b")

    check(index.keywordSearch("unicorn").isEmpty(), "no match")
    check(index.keywordSearch("cat", limit = 1).size == 1, "limit")
}

fun tokenizer() {
    check(HybridIndex.defaultTokens("Hello, WORLD! it's 2026_v2") == listOf("hello", "world", "it", "s", "2026", "v2"), "ASCII")
    val greek = "\u0394\u03ad\u03bb\u03c4\u03b1"
    check(HybridIndex.defaultTokens("caf\u00e9 $greek \u65e5\u672c") == listOf("caf\u00e9", greek.lowercase(), "\u65e5\u672c"), "other scripts")
    check(HybridIndex.defaultTokens("  ... ").isEmpty(), "nothing")
    val custom = HybridIndex(tokenizer = { text -> text.split(" ").filter { it.isNotEmpty() } })
    custom.add("x", "C++ rocks")
    check(custom.keywordSearch("C++").map { it.first } == listOf("x"), "custom tokenizer")
}

fun addReplaceRemove() {
    val index = sample()
    check(index.size == 4 && "a" in index, "size and contains")
    index.add("a", "printer printer printer")
    check(index.size == 4, "replacing keeps the count")
    check(index.keywordSearch("cat").map { it.first } == listOf("b"), "old text of a replaced document is gone")
    check(index.keywordSearch("printer").first().first == "a", "new text is searchable")
    check(index.remove("b") && !index.remove("b"), "remove once")
    check(index.keywordSearch("dog").isEmpty() && index.keywordSearch("cat").isEmpty(), "removed text is gone")
    for (id in listOf("a", "c", "d")) index.remove(id)
    check(index.size == 0 && index.keywordSearch("printer").isEmpty(), "empty again")
    index.add("e", "")
    check(index.keywordSearch("anything").isEmpty(), "an empty document is harmless")
}

fun vectors() {
    val index = HybridIndex(dimensions = 3)
    index.add("x", "x", floatArrayOf(1f, 0f, 0f))
    index.add("y", "y", floatArrayOf(0.9f, 0.1f, 0f))
    index.add("z", "z", floatArrayOf(-1f, 0f, 0f))
    index.add("zero", "zero", floatArrayOf(0f, 0f, 0f))
    index.add("words", "only words")
    val hits = index.vectorSearch(floatArrayOf(2f, 0f, 0f))
    check(hits.map { it.first } == listOf("x", "y", "zero", "z"), "cosine order, documents without vectors skipped: $hits")
    near(hits[0].second, 1.0, "same direction")
    near(hits[2].second, 0.0, "zero vector")
    near(hits[3].second, -1.0, "opposite")

    val original = floatArrayOf(0f, 1f, 0f)
    index.add("copy", "copy", original)
    original[1] = -1f
    check(index.vectorSearch(floatArrayOf(0f, 1f, 0f), limit = 1)[0].first == "copy", "the index keeps its own copy of a vector")

    throws<IllegalArgumentException>("wrong length") { index.add("bad", "bad", floatArrayOf(1f)) }
    throws<IllegalArgumentException>("NaN") { index.add("bad", "bad", floatArrayOf(Float.NaN, 0f, 0f)) }
    throws<IllegalArgumentException>("query length") { index.vectorSearch(floatArrayOf(1f)) }
    throws<IllegalArgumentException>("vector in a keyword-only index") { HybridIndex().add("v", "v", floatArrayOf(1f)) }
    throws<IllegalArgumentException>("vector search in a keyword-only index") { HybridIndex().vectorSearch(floatArrayOf(1f)) }
}

fun fusion() {
    // Rankings with known positions: RRF score = 1/(60 + keyword rank) + 1/(60 + vector rank).
    val keyword = listOf("a" to 9.0, "b" to 5.0, "c" to 1.0)
    val vector = listOf("c" to 0.9, "a" to 0.8, "d" to 0.1)
    val hits = HybridIndex.fuse(keyword, vector)
    check(hits.map { it.id } == listOf("a", "c", "b", "d"), "fused order: $hits")
    near(hits[0].score, 1.0 / 61 + 1.0 / 62, "a in both lists")
    near(hits[1].score, 1.0 / 63 + 1.0 / 61, "c in both lists")
    near(hits[2].score, 1.0 / 62, "b keyword only")
    check(hits[0].keywordRank == 1 && hits[0].vectorRank == 2 && hits[3].keywordRank == null && hits[3].vectorRank == 3, "ranks reported")

    val weighted = HybridIndex.fuse(keyword, vector, keywordWeight = 0.0)
    check(weighted.first().id == "c", "a zero weight ignores that list")
    check(HybridIndex.fuse(keyword, vector, limit = 2).size == 2, "limit")
    val tie = HybridIndex.fuse(listOf("p" to 1.0), listOf("q" to 1.0))
    check(tie.map { it.id } == listOf("p", "q"), "equal scores break by id")
}

fun hybridFindsWhatEachHalfMisses() {
    // Tiny two-dimensional "embeddings": the first axis means account access, the second means printing.
    fun articles(index: HybridIndex) = index.apply {
        add("reset", "How to change a forgotten password", floatArrayOf(0.95f, 0.05f))
        add("sso", "Signing in with your company single sign-on", floatArrayOf(0.85f, 0.1f))
        add("e1234", "Printer shows E1234: paper jam in tray 2", floatArrayOf(0.05f, 0.95f))
        add("toner", "Replacing the toner cartridge", floatArrayOf(0.1f, 0.9f))
    }
    val index = articles(HybridIndex(dimensions = 2, tokenizer = HybridIndex::englishTokens))

    // "I can't log in" shares no words with the password article; only the vector finds it.
    val login = index.search("I can't log in", floatArrayOf(1f, 0f), limit = 2)
    check(login.map { it.id } == listOf("reset", "sso"), "meaning found by vectors: $login")
    check(login[0].keywordRank == null && login[0].vectorRank == 1, "keyword search had nothing for it")

    // Without stopword removal, "in" matches two articles by keyword, and fusion counts
    // those weak matches as ranks 1 and 2. That is why englishTokens exists.
    val noisy = articles(HybridIndex(dimensions = 2)).search("I can't log in", floatArrayOf(1f, 0f), limit = 2)
    check(noisy[0].id == "sso" && noisy.none { it.id == "reset" }, "stopwords push weak keyword matches up: $noisy")

    // An error code is a single exact token; the keyword half puts it first.
    val code = index.search("E1234", floatArrayOf(0.2f, 0.8f), limit = 2)
    check(code[0].id == "e1234" && code[0].keywordRank == 1, "exact code found by keywords: $code")

    check(index.search("toner", null).map { it.id } == listOf("toner"), "keyword only")
    check(index.search(null, floatArrayOf(0f, 1f), limit = 1).map { it.id } == listOf("e1234"), "vector only")
    throws<IllegalArgumentException>("neither query nor vector") { index.search(null, null) }
    throws<IllegalArgumentException>("bad limit") { index.search("x", limit = 0) }
}

fun bruteForce() {
    // Random documents and vectors: every result must agree with a direct computation.
    val random = Random(11)
    val words = (0 until 40).map { "w$it" }
    val index = HybridIndex(dimensions = 8)
    val vectors = HashMap<String, FloatArray>()
    repeat(300) { i ->
        val id = "d$i"
        val v = FloatArray(8) { random.nextFloat() * 2 - 1 }
        vectors[id] = v
        index.add(id, (0 until random.nextInt(1, 30)).joinToString(" ") { words.random(random) }, v)
    }
    repeat(20) {
        val q = FloatArray(8) { random.nextFloat() * 2 - 1 }
        val got = index.vectorSearch(q, limit = 300)
        fun cos(a: FloatArray, b: FloatArray): Double {
            var d = 0.0; var na = 0.0; var nb = 0.0
            for (i in a.indices) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] }
            return d / sqrt(na * nb)
        }
        val want = vectors.entries.map { it.key to cos(q, it.value) }.sortedWith(compareByDescending<Pair<String, Double>> { it.second }.thenBy { it.first })
        check(got.size == 300 && got.zip(want).all { (g, w) -> abs(g.second - w.second) < 1e-5 }, "vector scores match a direct computation")
        val hybrid = index.search(words.random(random), q, limit = 10)
        check(hybrid.zipWithNext().all { (x, y) -> x.score >= y.score }, "hybrid results are sorted")
    }
}

fun stopwords() {
    check(HybridIndex.englishTokens("The cat is in the hat") == listOf("cat", "hat"), "stopwords removed")
    check(HybridIndex.ENGLISH_STOPWORDS.size == 33, "Lucene's list has 33 words")
}

fun options() {
    throws<IllegalArgumentException>("negative dimensions") { HybridIndex(dimensions = -1) }
    throws<IllegalArgumentException>("b above 1") { HybridIndex(b = 1.5) }
    throws<IllegalArgumentException>("negative k1") { HybridIndex(k1 = -1.0) }
    val noLengthNorm = HybridIndex(b = 0.0).apply {
        add("short", "cat")
        add("long", "cat and a great many other words in a long text")
    }
    val hits = noLengthNorm.keywordSearch("cat")
    near(hits[0].second, hits[1].second, "with b = 0 length does not matter")
}

fun main() {
    bm25MatchesTheFormula()
    tokenizer()
    addReplaceRemove()
    vectors()
    fusion()
    hybridFindsWhatEachHalfMisses()
    bruteForce()
    stopwords()
    options()
    println("$checks checks, $failures failed")
    exitProcess(if (failures == 0) 0 else 1)
}
