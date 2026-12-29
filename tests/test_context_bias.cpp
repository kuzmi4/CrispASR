// tests/test_context_bias.cpp — Catch2 unit tests for CTC-WS phrase-boost trie.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "core/asr_context_bias.h"
#include "cohere_v2_hotwords.h"

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <vector>
#include <string>

using namespace core_context_bias;

// ── Helpers ──────────────────────────────────────────────────────────

// Trivial "tokenizer": each character maps to its ASCII value.
static std::vector<int32_t> char_tokenize(const std::string& s) {
    std::vector<int32_t> ids;
    for (char c : s)
        ids.push_back((int32_t)(unsigned char)c);
    return ids;
}

// ── Trie construction ────────────────────────────────────────────────

TEST_CASE("empty trie", "[context_bias]") {
    Trie trie;
    REQUIRE(trie.empty());

    MatchState st;
    std::vector<float> logits(256, 0.0f);
    apply_bias(trie, st, logits.data(), 256, 2.0f, -1);
    // All logits should remain zero — no bias applied
    float sum = std::accumulate(logits.begin(), logits.end(), 0.0f);
    REQUIRE(sum == 0.0f);
}

TEST_CASE("single hotword insert + match", "[context_bias]") {
    Trie trie;
    // Insert "cat" as token IDs [99, 97, 116]
    trie.insert({99, 97, 116}, 5.0f);
    trie.build_failure_links();
    REQUIRE_FALSE(trie.empty());

    MatchState st;
    const int V = 256;
    const float boost = 2.0f;

    // At root nothing is boosted: a hint does not start a hotword
    std::vector<float> logits(V, 0.0f);
    apply_bias(trie, st, logits.data(), V, boost, -1);
    REQUIRE(logits[99] == 0.0f); // 'c' not boosted
    REQUIRE(logits[97] == 0.0f);

    // Advance with 'c' (99)
    advance(trie, st, 99);
    std::fill(logits.begin(), logits.end(), 0.0f);
    apply_bias(trie, st, logits.data(), V, boost, -1);
    REQUIRE(logits[97] > 0.0f); // 'a' boosted (continues "ca")
    // a new "cat" start via the failure link to the root is not boosted
    REQUIRE(logits[99] == 0.0f);

    // Advance with 'a' (97)
    advance(trie, st, 97);
    std::fill(logits.begin(), logits.end(), 0.0f);
    apply_bias(trie, st, logits.data(), V, boost, -1);
    // 't' (116) should get boost + endpoint boost (5.0)
    REQUIRE(logits[116] >= boost + 5.0f);

    // Advance with 't' — hotword complete, back to root-ish
    advance(trie, st, 116);
}

TEST_CASE("multiple hotwords with overlap", "[context_bias]") {
    Trie trie;
    // "ab" and "abc"
    trie.insert({1, 2}, 3.0f);
    trie.insert({1, 2, 3}, 5.0f);
    trie.build_failure_links();

    MatchState st;
    const int V = 10;
    const float boost = 1.0f;

    // Root: nothing is boosted
    std::vector<float> logits(V, 0.0f);
    apply_bias(trie, st, logits.data(), V, boost, -1);
    REQUIRE(logits[1] == 0.0f);

    advance(trie, st, 1);
    std::fill(logits.begin(), logits.end(), 0.0f);
    apply_bias(trie, st, logits.data(), V, boost, -1);
    // Token 2 ('b') should be boosted
    REQUIRE(logits[2] > 0.0f);

    advance(trie, st, 2);
    std::fill(logits.begin(), logits.end(), 0.0f);
    apply_bias(trie, st, logits.data(), V, boost, -1);
    // Token 3 ('c') should be boosted (continues "abc")
    REQUIRE(logits[3] > 0.0f);
}

TEST_CASE("mismatch resets via failure links", "[context_bias]") {
    Trie trie;
    trie.insert({1, 2, 3}, 5.0f);
    trie.build_failure_links();

    MatchState st;

    // Match prefix "1, 2"
    advance(trie, st, 1);
    advance(trie, st, 2);

    // Now mismatch with token 9 — should reset
    advance(trie, st, 9);
    REQUIRE(st.node == 0); // back at root

    // Back at the root nothing is boosted until the decoder starts the form
    std::vector<float> logits(10, 0.0f);
    apply_bias(trie, st, logits.data(), 10, 1.0f, -1);
    REQUIRE(logits[1] == 0.0f);
}

TEST_CASE("failure link suffix match", "[context_bias]") {
    Trie trie;
    // "abc" and "bc"
    trie.insert({1, 2, 3}, 5.0f);
    trie.insert({2, 3}, 3.0f);
    trie.build_failure_links();

    MatchState st;
    // Start matching "a, b"
    advance(trie, st, 1); // in "a" prefix
    advance(trie, st, 2); // in "ab" prefix

    // Now mismatch with 9 — should fall back.
    // But "b" is a prefix of "bc", so via failure links we might land
    // at the "b" node of the "bc" pattern.
    advance(trie, st, 9);
    // After mismatch, we should be back at root
    // (9 is not a child of any node in the "bc" path either)
}

TEST_CASE("apply_bias counts a suffix endpoint once, not twice", "[context_bias]") {
    // "abc" and "bc": the loop walks the failure chain itself, so the child's
    // endpoint boost is its own (5 and 3), never the suffix aggregate (8).
    Trie trie;
    trie.insert({1, 2, 3}, 5.0f);
    trie.insert({2, 3}, 3.0f);
    trie.build_failure_links();
    MatchState st;
    advance(trie, st, 1);
    advance(trie, st, 2);
    std::vector<float> logits(10, 0.0f);
    apply_bias(trie, st, logits.data(), 10, 1.0f, -1);
    REQUIRE_THAT(logits[3], Catch::Matchers::WithinAbs((1.0f + 5.0f) + (1.0f + 3.0f), 1e-6f));
}

// ── parse_hotwords ───────────────────────────────────────────────────

TEST_CASE("parse_hotwords basic", "[context_bias]") {
    auto hw = parse_hotwords("Acme Corp, Sandra Berenz, GPU-PB");
    REQUIRE(hw.size() == 3);
    REQUIRE(hw[0] == "Acme Corp");
    REQUIRE(hw[1] == "Sandra Berenz");
    REQUIRE(hw[2] == "GPU-PB");
}

TEST_CASE("parse_hotwords with boost suffix", "[context_bias]") {
    auto hw = parse_hotwords("Berenz^5.0, NVIDIA^3.0, plain");
    REQUIRE(hw.size() == 3);
    REQUIRE(hw[0] == "Berenz^5.0");
    REQUIRE(hw[1] == "NVIDIA^3.0");
    REQUIRE(hw[2] == "plain");
}

TEST_CASE("parse_hotwords empty and whitespace", "[context_bias]") {
    REQUIRE(parse_hotwords("").empty());
    REQUIRE(parse_hotwords("  ,  ,  ").empty());
    auto hw = parse_hotwords("  foo  ,  bar  ");
    REQUIRE(hw.size() == 2);
    REQUIRE(hw[0] == "foo");
    REQUIRE(hw[1] == "bar");
}

// ── build_trie convenience ───────────────────────────────────────────

TEST_CASE("build_trie with char tokenizer", "[context_bias]") {
    auto trie = build_trie({"cat", "car"}, char_tokenize, 2.0f);
    REQUIRE_FALSE(trie.empty());
    // Should have nodes for: root → c → a → t, and c → a → r
    // At least 5 nodes: root, c, a, t, r
    REQUIRE(trie.nodes.size() >= 5);
}

TEST_CASE("build_trie with boost suffix", "[context_bias]") {
    auto trie = build_trie({"cat^10.0"}, char_tokenize, 2.0f);
    REQUIRE_FALSE(trie.empty());

    MatchState st;
    advance(trie, st, 'c');
    advance(trie, st, 'a');

    // At "ca" node, 't' should get boost + 10.0 endpoint
    std::vector<float> logits(256, 0.0f);
    apply_bias(trie, st, logits.data(), 256, 1.5f, -1);
    REQUIRE(logits['t'] >= 11.5f); // 1.5 prefix + 10.0 endpoint
}

// ── edge cases ───────────────────────────────────────────────────────

TEST_CASE("single-token hotword", "[context_bias]") {
    Trie trie;
    trie.insert({42}, 5.0f);
    trie.build_failure_links();

    MatchState st;
    std::vector<float> logits(100, 0.0f);
    apply_bias(trie, st, logits.data(), 100, 1.0f, -1);
    // A one-token hotword starts at the root, so it is never boosted
    REQUIRE(logits[42] == 0.0f);
}

TEST_CASE("token ID out of vocab range ignored", "[context_bias]") {
    Trie trie;
    trie.insert({999}, 5.0f); // token 999 > vocab size 100
    trie.build_failure_links();

    MatchState st;
    std::vector<float> logits(100, 0.0f);
    apply_bias(trie, st, logits.data(), 100, 1.0f, -1);
    // Should not crash, and no logit should be modified
    float sum = std::accumulate(logits.begin(), logits.end(), 0.0f);
    REQUIRE(sum == 0.0f);
}

TEST_CASE("repeated advance and reset", "[context_bias]") {
    Trie trie;
    trie.insert({1, 2, 3}, 5.0f);
    trie.build_failure_links();

    MatchState st;

    // Match full sequence twice
    for (int rep = 0; rep < 2; rep++) {
        advance(trie, st, 1);
        advance(trie, st, 2);
        advance(trie, st, 3);
    }

    // Manual reset
    st.reset();
    REQUIRE(st.node == 0);
}

// ── tokenize_spm_form (F8) ───────────────────────────────────────────

namespace {
const std::string U = "\xE2\x96\x81"; // ▁

// Synthetic SentencePiece vocab; the index is the token id.
const std::vector<std::string> kVocab = {
    "<unk>",  // 0
    U,        // 1
    U + "к",  // 2
    "ли",     // 3
    "к",      // 4
    "ха",     // 5
    "у",      // 6
    "с",      // 7
    U + "ка", // 8
    "ф",      // 9
    "а",      // 10
    U + "Ka", // 11
    "fka",    // 12
    U + "ka", // 13
    "f",      // 14
    U + "x",  // 15 — blank_id in these tests
    "x",      // 16
    "<",      // 17
    "unk>",   // 18
};
const int32_t kBlank = 15;

std::vector<int32_t> tok(const std::string& form) {
    return tokenize_spm_form(kVocab, kBlank, form);
}
} // namespace

TEST_CASE("tokenize_spm_form: leading ▁, greedy longest piece, UTF-8", "[context_bias]") {
    // ▁ка beats ▁к; Cyrillic pieces are multi-byte.
    REQUIRE(tok("кафка") == std::vector<int32_t>{8, 9, 4, 10});
}

TEST_CASE("tokenize_spm_form: space, tab and repeated spaces become one ▁", "[context_bias]") {
    // "клик хаус": no ▁х piece, so the inner separator is a lone ▁ (open decision 1
    // of the T3.1 plan) — the form stays.
    const std::vector<int32_t> want = {2, 3, 4, 1, 5, 6, 7};
    REQUIRE(tok("клик хаус") == want);
    REQUIRE(tok("клик\tхаус") == want);
    REQUIRE(tok("клик  \t хаус") == want);
}

TEST_CASE("tokenize_spm_form: uncovered character drops the whole form", "[context_bias]") {
    REQUIRE(tok("кафкаz").empty());
    REQUIRE(tok("кz").empty());
}

TEST_CASE("tokenize_spm_form: <…> pieces and blank_id never match", "[context_bias]") {
    // "x" after ▁ would match ▁x (blank_id) — must fall to the lone ▁ + "x",
    // and a lone ▁ as the first piece drops the form.
    REQUIRE(tok("x").empty());
    // "<unk>" in the form is not the <unk> piece: it is covered by "<" + "unk>"
    // only after a lone ▁ first piece — dropped as well.
    REQUIRE(tok("<unk>").empty());
    // Inside a form: ▁к + "<" + "unk>" (never id 0).
    REQUIRE(tok("к<unk>") == std::vector<int32_t>{2, 17, 18});
}

TEST_CASE("tokenize_spm_form: lone ▁ as the first piece drops the form", "[context_bias]") {
    // No ▁л piece: the form would start with a lone ▁.
    REQUIRE(tok("ли").empty());
}

TEST_CASE("tokenize_spm_form: case is kept", "[context_bias]") {
    REQUIRE(tok("Kafka") == std::vector<int32_t>{11, 12});
    REQUIRE(tok("kafka") == std::vector<int32_t>{13, 12});
}

TEST_CASE("blank gate: no bias when blank wins unbiased", "[context_bias]") {
    Trie trie;
    trie.insert({1, 2}, 5.0f);
    trie.build_failure_links();
    MatchState st;
    advance(trie, st, 1); // the decoder started the form on its own
    const int V = 10, blank = 9;

    // Pause: blank leads the field by more than the margin — logits stay untouched.
    std::vector<float> pause(V, 0.0f);
    pause[blank] = 3.0f;
    apply_bias(trie, st, pause.data(), V, 4.0f, blank);
    REQUIRE(pause[2] == 0.0f);

    // A blank that only squeaks past the next token inside a word is not a pause.
    std::vector<float> narrow(V, 0.0f);
    narrow[blank] = 0.5f;
    apply_bias(trie, st, narrow.data(), V, 4.0f, blank);
    REQUIRE(narrow[2] == 9.0f); // boost 4 + the ID-mode endpoint boost 5

    // Speech: another token wins — the continuation is boosted.
    std::vector<float> speech(V, 0.0f);
    speech[blank] = 0.5f;
    speech[3] = 1.0f;
    apply_bias(trie, st, speech.data(), V, 4.0f, blank);
    REQUIRE(speech[2] > speech[3]);

    // -1 disables the gate.
    std::vector<float> off(V, 0.0f);
    off[blank] = 0.5f;
    apply_bias(trie, st, off.data(), V, 4.0f, -1);
    REQUIRE(off[2] > off[blank]);
}

TEST_CASE("confidence margin gate: ID mode skips candidates too far below the best non-blank", "[context_bias]") {
    Trie trie;
    trie.insert({1, 2}, 5.0f);
    trie.insert({1, 3}, 5.0f);
    trie.build_failure_links();
    trie.conf_margin = 0.2f;
    MatchState st;
    advance(trie, st, 1);
    const int V = 10, blank = 9;

    std::vector<float> logits(V, 0.0f);
    logits[4] = 2.0f; // best non-blank, not a candidate
    logits[2] = 1.9f; // gap 0.1 <= 0.2 -> boosted (2 + endpoint 5)
    logits[3] = 1.5f; // gap 0.5 > 0.2 -> untouched
    apply_bias(trie, st, logits.data(), V, 2.0f, blank);
    REQUIRE(logits[2] == 1.9f + 7.0f);
    REQUIRE(logits[3] == 1.5f);
    REQUIRE(logits[4] == 2.0f);
    REQUIRE(logits[blank] == 0.0f);

    // Blank is excluded from the best non-blank: a high blank does not gate.
    Trie high_blank = trie;
    high_blank.blank_margin = 100.0f;
    std::fill(logits.begin(), logits.end(), 0.0f);
    logits[blank] = 10.0f;
    logits[4] = 2.0f;
    logits[2] = 1.9f; // gap to best non-blank 0.1 -> boosted
    logits[3] = 1.0f; // gap 1.0 -> untouched
    apply_bias(high_blank, st, logits.data(), V, 2.0f, blank);
    REQUIRE(logits[2] == 1.9f + 7.0f);
    REQUIRE(logits[3] == 1.0f);
    REQUIRE(logits[blank] == 10.0f);

    // margin 0 restores the old behavior: both candidates take the boost.
    Trie old = trie;
    old.conf_margin = 0.0f;
    std::fill(logits.begin(), logits.end(), 0.0f);
    logits[4] = 2.0f;
    logits[2] = 1.0f;
    logits[3] = 0.0f;
    apply_bias(old, st, logits.data(), V, 2.0f, blank);
    REQUIRE(logits[2] == 1.0f + 7.0f);
    REQUIRE(logits[3] == 7.0f);
}

TEST_CASE("confidence margin gate: ID mode handles invalid blank and tiny vocab safely", "[context_bias]") {
    Trie trie;
    trie.insert({1, 2}, 5.0f);
    trie.build_failure_links();
    trie.conf_margin = 0.2f;
    MatchState st;
    advance(trie, st, 1);
    const int V = 10;

    // -1 and >= n_vocab disable both gates: the boost lands despite the gap.
    for (int blank : {-1, V}) {
        std::vector<float> logits(V, 0.0f);
        logits[4] = 5.0f;
        apply_bias(trie, st, logits.data(), V, 2.0f, blank);
        REQUIRE(logits[2] == 7.0f);
    }

    // n_vocab < 2: the candidate is out of range and the gate is off.
    float one[1] = {0.0f};
    apply_bias(trie, st, one, 1, 2.0f, 0);
    REQUIRE(one[0] == 0.0f);

    // An out-of-range candidate id is still ignored with the gate on.
    Trie big;
    big.insert({1, 999}, 5.0f);
    big.build_failure_links();
    big.conf_margin = 0.2f;
    MatchState st2;
    advance(big, st2, 1);
    std::vector<float> logits(V, 0.0f);
    apply_bias(big, st2, logits.data(), V, 2.0f, 9);
    REQUIRE(std::accumulate(logits.begin(), logits.end(), 0.0f) == 0.0f);
}

// ── Text mode (fold_case) ────────────────────────────────────────────

namespace {
// A character-level vocab like nemotron's: the hint `Сре` is ▁С ре, the
// decoder's own spelling is ▁С Р Е.
const std::string S = "\xE2\x96\x81"; // ▁
const std::vector<std::string> kText = {
    "<blk>",   // 0 — blank
    S + "С",   // 1
    "ре",      // 2
    "Р",       // 3
    "Е",       // 4
    S + "и",   // 5
    "н",       // 6
    "р",       // 7
    "е",       // 8
    S,         // 9
    "э",       // 10
    S + "с",   // 11
    "<0xD0>",  // 12
};
const int32_t kTextBlank = 0;

Trie text_trie(const std::vector<std::string>& forms, float boost) {
    Trie trie;
    for (const auto& f : forms)
        trie.insert(tokenize_spm_form(kText, kTextBlank, f), boost);
    trie.build_failure_links();
    trie.fold_case(kText, kTextBlank);
    return trie;
}

std::vector<float> biased(const Trie& trie, const MatchState& st, float boost) {
    std::vector<float> logits(kText.size(), 0.0f);
    logits[5] = 0.1f; // a non-blank wins: the blank gate stays open
    apply_bias(trie, st, logits.data(), (int)logits.size(), boost, kTextBlank);
    logits[5] -= 0.1f;
    return logits;
}
} // namespace

TEST_CASE("fold_case: the decoder's own spelling of a form is boosted", "[context_bias]") {
    // Recheo dictation: the hint `Сре` pulled `▁С Р Е` onto `ре` → "Сренженер".
    const Trie trie = text_trie({"Сре"}, 5.0f);
    MatchState st;
    REQUIRE(biased(trie, st, 2.0f)[1] == 0.0f); // the start is never boosted

    advance(trie, st, 1); // ▁С
    auto lg = biased(trie, st, 2.0f);
    // ре (the hint's spelling), Р and р alike: the decoder keeps its own
    // spelling; ре ending the form at once gets no endpoint bonus over Р.
    REQUIRE(lg[2] == 2.0f);
    REQUIRE(lg[3] == 2.0f);
    REQUIRE(lg[7] == 2.0f);
    REQUIRE(lg[5] == 0.0f); // ▁и does not continue the form

    advance(trie, st, 3); // Р
    lg = biased(trie, st, 2.0f);
    REQUIRE(lg[4] == 2.0f); // Е ends the form
    REQUIRE(lg[8] == 2.0f);
    REQUIRE(lg[2] == 0.0f); // ре would read "срре"

    advance(trie, st, 4); // Е — the form is complete, nothing continues it
    lg = biased(trie, st, 2.0f);
    REQUIRE(std::all_of(lg.begin(), lg.end(), [](float x) { return x == 0.0f; }));
}

TEST_CASE("fold_case: case variants are one form", "[context_bias]") {
    const Trie trie = text_trie({"Сре", "сре"}, 5.0f);
    MatchState st;
    advance(trie, st, 11); // ▁с starts the same folded form
    REQUIRE(biased(trie, st, 2.0f)[2] == 2.0f); // boosted once, not per variant
}

TEST_CASE("fold_case: a broken match restarts on the same token", "[context_bias]") {
    const Trie trie = text_trie({"Сре"}, 5.0f);
    MatchState st;
    advance(trie, st, 1); // ▁С
    advance(trie, st, 5); // ▁и — off the form
    REQUIRE(st.node == 0);
    advance(trie, st, 1); // ▁С again
    REQUIRE(biased(trie, st, 2.0f)[2] == 2.0f);
    advance(trie, st, 12); // a byte piece never matches
    REQUIRE(st.node == 0);
}

TEST_CASE("fold_case: a lone ▁ does not start a form", "[context_bias]") {
    // ▁С is a piece, so `Сэ` is covered; a decoder at a lone ▁ must not get
    // the second letter of every form boosted.
    const Trie trie = text_trie({"Сре"}, 5.0f);
    MatchState st;
    advance(trie, st, 9); // ▁
    REQUIRE(st.node != 0);
    const auto lg = biased(trie, st, 2.0f);
    REQUIRE(std::all_of(lg.begin(), lg.end(), [](float x) { return x == 0.0f; }));
}

TEST_CASE("fold_case: the blank gate holds in text mode", "[context_bias]") {
    const Trie trie = text_trie({"Сре"}, 5.0f);
    MatchState st;
    advance(trie, st, 1);
    std::vector<float> pause(kText.size(), 0.0f);
    pause[kTextBlank] = 3.0f;
    apply_bias(trie, st, pause.data(), (int)pause.size(), 2.0f, kTextBlank);
    REQUIRE(pause[2] == 0.0f);
}

// Confidence-margin gate, text mode: candidates more than conf_margin
// below the best non-blank logit stay untouched; margin 0 keeps the old path.
TEST_CASE("confidence margin gate: text mode gates each candidate by one best non-blank", "[context_bias]") {
    Trie trie = text_trie({"Сре"}, 5.0f);
    trie.conf_margin = 0.2f;
    MatchState st;
    advance(trie, st, 1); // ▁С — depth 2; candidates: ре (2), Р (3), р (7)

    // Best non-blank `э` (10) is 2.0. Both candidates at 1.9 are inside the
    // margin and take the flat boost, even though boosting the first one raises
    // its logit above the earlier best value: the best is computed once.
    std::vector<float> logits(kText.size(), 0.0f);
    logits[10] = 2.0f;
    logits[2] = 1.9f;
    logits[7] = 1.9f;
    logits[3] = 1.5f; // gap 0.5 > 0.2 -> untouched
    apply_bias(trie, st, logits.data(), (int)logits.size(), 2.0f, kTextBlank);
    REQUIRE(logits[2] == 1.9f + 2.0f);
    REQUIRE(logits[7] == 1.9f + 2.0f);
    REQUIRE(logits[3] == 1.5f);
    REQUIRE(logits[10] == 2.0f);
    REQUIRE(logits[kTextBlank] == 0.0f);
}

TEST_CASE("confidence margin gate: text mode excludes blank and 0 restores old behavior", "[context_bias]") {
    Trie trie = text_trie({"Сре"}, 5.0f);
    trie.blank_margin = 100.0f; // keep the blank gate open for a high blank
    trie.conf_margin = 0.2f;
    MatchState st;
    advance(trie, st, 1);

    // Blank at 10 is the global best, but only non-blank tokens count.
    std::vector<float> logits(kText.size(), 0.0f);
    logits[kTextBlank] = 10.0f;
    logits[10] = 2.0f;
    logits[2] = 1.9f; // gap to the best non-blank 0.1 -> boosted
    logits[3] = 1.0f; // gap 1.0 -> untouched
    apply_bias(trie, st, logits.data(), (int)logits.size(), 2.0f, kTextBlank);
    REQUIRE(logits[2] == 1.9f + 2.0f);
    REQUIRE(logits[3] == 1.0f);
    REQUIRE(logits[kTextBlank] == 10.0f);

    // margin 0: the gate is off, both continue the form.
    Trie old = trie;
    old.conf_margin = 0.0f;
    std::fill(logits.begin(), logits.end(), 0.0f);
    logits[kTextBlank] = 10.0f;
    logits[10] = 2.0f;
    logits[2] = 1.9f;
    logits[3] = 1.0f;
    apply_bias(old, st, logits.data(), (int)logits.size(), 2.0f, kTextBlank);
    REQUIRE(logits[2] == 1.9f + 2.0f);
    REQUIRE(logits[3] == 1.0f + 2.0f);
}

TEST_CASE("confidence margin gate: text mode leaves root, shallow depth and no match unchanged", "[context_bias]") {
    Trie trie = text_trie({"Сре"}, 5.0f);
    trie.conf_margin = 0.2f;
    MatchState st;
    std::vector<float> logits(kText.size(), 0.0f);
    logits[10] = 2.0f;
    logits[2] = 0.0f;
    const auto before = logits;

    apply_bias(trie, st, logits.data(), (int)logits.size(), 2.0f, kTextBlank); // root
    REQUIRE(logits == before);

    advance(trie, st, 9); // lone ▁: depth 1
    apply_bias(trie, st, logits.data(), (int)logits.size(), 2.0f, kTextBlank);
    REQUIRE(logits == before);

    st.reset();
    advance(trie, st, 5); // ▁и — not a form start, state back at the root
    apply_bias(trie, st, logits.data(), (int)logits.size(), 2.0f, kTextBlank);
    REQUIRE(logits == before);
}

TEST_CASE("confidence margin gate: text mode handles invalid blank and tiny vocab safely", "[context_bias]") {
    Trie trie = text_trie({"Сре"}, 5.0f);
    trie.conf_margin = 0.2f;
    MatchState st;
    advance(trie, st, 1);

    // -1 and >= n_vocab disable both gates: the boost lands despite the gap.
    for (int blank : {-1, (int)kText.size()}) {
        std::vector<float> logits(kText.size(), 0.0f);
        logits[10] = 5.0f;
        apply_bias(trie, st, logits.data(), (int)logits.size(), 2.0f, blank);
        REQUIRE(logits[2] == 2.0f);
    }

    // n_vocab < 2: candidates are out of range and the gate is off.
    float one[1] = {0.0f};
    apply_bias(trie, st, one, 1, 2.0f, 0);
    REQUIRE(one[0] == 0.0f);
    float none[1] = {0.0f};
    apply_bias(trie, st, none, 0, 2.0f, 0);
    REQUIRE(none[0] == 0.0f);
}

// ── Env-driven tuning (Context-Assist: margin gate, depth ramp) ───────

namespace {
// Sets `key` for load_tuning() and clears it again, so one case cannot leak
// into the next and the developer's shell stays clean.
struct ScopedEnv {
    std::string key;
    explicit ScopedEnv(std::string k, const char* v) : key(std::move(k)) {
        if (v)
            setenv(key.c_str(), v, 1);
        else
            unsetenv(key.c_str());
    }
    ~ScopedEnv() { unsetenv(key.c_str()); }
};

// ▁С is already matched; `Р` (3) is the best non-blank, `э` (10) never
// continues a form.
std::vector<float> frame(float blank, float other) {
    std::vector<float> lg(kText.size(), 0.0f);
    lg[kTextBlank] = blank;
    lg[10] = other;
    return lg;
}

// ▁С matched in a fresh trie with the margin set to `margin` (nullptr = unset).
std::vector<float> after_margin(const char* margin, float blank, float other, float boost) {
    const ScopedEnv env("CRISPASR_HW_BLANK_MARGIN", margin);
    Trie trie = text_trie({"Сре"}, 5.0f);
    trie.load_tuning();
    MatchState st;
    advance(trie, st, 1);
    auto lg = frame(blank, other);
    apply_bias(trie, st, lg.data(), (int)lg.size(), boost, kTextBlank);
    return lg;
}
} // namespace

TEST_CASE("margin gate: a narrow blank lead still takes the hint", "[context_bias]") {
    // Blank leads `Р` by 2.0 nat — a blank in the middle of a word. The plan's
    // case: `▁ворк` + blank −1.83 over `▁три` had to give way to the hint.
    // The gate closes only above the margin, so 2 < 3 keeps the hint alive.
    REQUIRE(after_margin("3", 3.0f, 1.0f, 2.0f)[2] == 2.0f); // 2 < 3 → boosted
    REQUIRE(after_margin("1", 3.0f, 1.0f, 2.0f)[2] == 0.0f); // 2 > 1 → a pause
    REQUIRE(after_margin(nullptr, 3.0f, 1.0f, 2.0f)[2] == 0.0f); // the 0.5-nat default
}

TEST_CASE("margin gate: 0.5 nat by default, 0 restores the argmax rule", "[context_bias]") {
    // A quarter-nat blank lead is inside a word: the default lets the hint in.
    REQUIRE(after_margin(nullptr, 1.25f, 1.0f, 2.0f)[2] == 2.0f);
    // `=0` is the gate of the earlier pins: any blank lead wins.
    REQUIRE(after_margin("0", 1.25f, 1.0f, 2.0f)[2] == 0.0f);

    // Blank not leading at all: the flat boost, nothing else moves.
    const auto lg = after_margin("0", 0.5f, 1.0f, 2.0f);
    REQUIRE(lg[2] == 2.0f);
    REQUIRE(lg[3] == 2.0f); // Р continues the form too
    REQUIRE(lg[10] == 1.0f);
    REQUIRE(lg[kTextBlank] == 0.5f);
}

TEST_CASE("margin gate: -1 has no gate at any margin", "[context_bias]") {
    const char* const margins[] = {"0", "100", nullptr};
    for (const char* margin : margins) {
        const ScopedEnv env("CRISPASR_HW_BLANK_MARGIN", margin);
        Trie trie = text_trie({"Сре"}, 5.0f);
        trie.load_tuning();
        MatchState st;
        advance(trie, st, 1);
        auto lg = frame(100.0f, 0.0f);
        apply_bias(trie, st, lg.data(), (int)lg.size(), 2.0f, -1);
        REQUIRE(lg[2] == 2.0f);
    }
}

TEST_CASE("ramp: the boost climbs with the matched depth", "[context_bias]") {
    Trie trie;
    {
        const ScopedEnv env("CRISPASR_HW_RAMP", "6,2,0.5");
        trie.load_tuning();
    }
    REQUIRE(trie.depth_factor(2) == 0.5f);
    REQUIRE(trie.depth_factor(6) == 2.0f);
    REQUIRE(trie.depth_factor(11) == 2.0f);
    for (int d = 2; d < 6; d++)
        REQUIRE(trie.depth_factor(d) <= trie.depth_factor(d + 1));

    // ...and apply_bias multiplies by it: at depth 2 the boost is halved.
    const ScopedEnv env("CRISPASR_HW_RAMP", "6,2,0.5");
    Trie t = text_trie({"Сре"}, 5.0f);
    t.load_tuning();
    MatchState st;
    advance(t, st, 1); // ▁С — match depth 2
    auto lg = frame(0.0f, 1.0f);
    apply_bias(t, st, lg.data(), (int)lg.size(), 2.0f, kTextBlank);
    REQUIRE(lg[2] == 1.0f); // 2 × r(2) = 2 × 0.5
}

TEST_CASE("ramp: unset or malformed keeps the flat boost", "[context_bias]") {
    const char* const ramps[] = {nullptr, "6,2", "2,2,0.5", "6,0.5,2"};
    for (const char* ramp : ramps) {
        const ScopedEnv env("CRISPASR_HW_RAMP", ramp);
        Trie trie = text_trie({"Сре"}, 5.0f);
        trie.load_tuning();
        MatchState st;
        advance(trie, st, 1);
        auto lg = frame(0.0f, 1.0f);
        apply_bias(trie, st, lg.data(), (int)lg.size(), 2.0f, kTextBlank);
        REQUIRE(lg[2] == 2.0f);
        REQUIRE(lg[3] == 2.0f);
    }
}

TEST_CASE("ramp: the start and a lone ▁ stay unboosted", "[context_bias]") {
    const ScopedEnv env("CRISPASR_HW_RAMP", "4,2,0.5");
    Trie trie = text_trie({"Сре"}, 5.0f);
    trie.load_tuning();
    auto before = frame(0.0f, 1.0f);
    auto lg = before;
    MatchState st;
    apply_bias(trie, st, lg.data(), (int)lg.size(), 2.0f, kTextBlank); // at the root
    REQUIRE(lg == before);
    advance(trie, st, 9); // a lone ▁, depth 1
    apply_bias(trie, st, lg.data(), (int)lg.size(), 2.0f, kTextBlank);
    REQUIRE(lg == before);
}

TEST_CASE("fold_utf8: ASCII and Cyrillic fold, ё stays apart from е", "[context_bias]") {
    REQUIRE(fold_utf8("SRE") == U"sre");
    REQUIRE(fold_utf8("СРЕ") == U"сре");
    REQUIRE(fold_utf8("Ёж") == U"ёж");
    REQUIRE(fold_utf8("ё") != fold_utf8("е"));
    REQUIRE(fold_utf8("\xD0").empty());
}

// ── apply_bias_ar: start vs continue boost (cohere_v2 greedy decoding) ──

TEST_CASE("apply_bias_ar on an empty trie is a no-op", "[context_bias]") {
    Trie trie;
    MatchState st;
    std::vector<float> logits(256, 1.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    for (float x : logits)
        REQUIRE(x == 1.0f);
}

TEST_CASE("apply_bias_ar: start boost at the root, continue boost inside a match", "[context_bias]") {
    auto trie = build_trie({"cat"}, char_tokenize, 0.0f);
    MatchState st;
    std::vector<float> logits(256, 0.0f);

    // Nothing started: only the first token of the hotword, by the start boost.
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    REQUIRE_THAT(logits['c'], Catch::Matchers::WithinAbs(2.0f, 1e-6f));
    REQUIRE(logits['a'] == 0.0f);
    REQUIRE(logits['t'] == 0.0f);

    // After "c": "a" continues it (continue boost), and "c" can still start a
    // new one from the root (start boost).
    advance(trie, st, 'c');
    std::fill(logits.begin(), logits.end(), 0.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    REQUIRE_THAT(logits['a'], Catch::Matchers::WithinAbs(4.0f, 1e-6f));
    REQUIRE_THAT(logits['c'], Catch::Matchers::WithinAbs(2.0f, 1e-6f));
    REQUIRE(logits['t'] == 0.0f);

    // A token that leaves the hotword drops back to the root.
    advance(trie, st, 'x');
    REQUIRE(st.node == 0);
}

TEST_CASE("apply_bias_ar gives a weak first token no start boost", "[context_bias]") {
    auto trie = build_trie({"cat", "dog"}, char_tokenize, 0.0f);
    trie.nodes[trie.nodes[0].children.at('c')].weak_start = true;
    MatchState st;
    std::vector<float> logits(256, 0.0f);

    // Only "dog" gets the start boost.
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    REQUIRE(logits['c'] == 0.0f);
    REQUIRE_THAT(logits['d'], Catch::Matchers::WithinAbs(2.0f, 1e-6f));

    // Once the decoder writes "c" on its own, "a" still gets the continue boost.
    advance(trie, st, 'c');
    std::fill(logits.begin(), logits.end(), 0.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    REQUIRE_THAT(logits['a'], Catch::Matchers::WithinAbs(4.0f, 1e-6f));
    REQUIRE(logits['c'] == 0.0f);
}

TEST_CASE("apply_bias_ar adds a word's own ^weight on the completing token", "[context_bias]") {
    auto trie = build_trie({"ab^1.5"}, char_tokenize, 0.0f);
    MatchState st;
    advance(trie, st, 'a');
    std::vector<float> logits(256, 0.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    REQUIRE_THAT(logits['b'], Catch::Matchers::WithinAbs(4.0f + 1.5f, 1e-6f));
}

TEST_CASE("apply_bias_ar ignores token ids outside the vocabulary", "[context_bias]") {
    Trie trie;
    trie.insert({300, 5}, 0.0f);
    trie.build_failure_links();
    MatchState st;
    std::vector<float> logits(256, 0.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f); // id 300 >= n_vocab: must not write
    for (float x : logits)
        REQUIRE(x == 0.0f);
}

TEST_CASE("apply_bias_ar follows failure links into a suffix hotword", "[context_bias]") {
    // "ab" and "bc": after "a","b" the state is inside "ab" (complete), and its
    // failure link points into "bc", so "c" continues that one.
    auto trie = build_trie({"ab", "bc"}, char_tokenize, 0.0f);
    MatchState st;
    advance(trie, st, 'a');
    advance(trie, st, 'b');
    std::vector<float> logits(256, 0.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    REQUIRE_THAT(logits['c'], Catch::Matchers::WithinAbs(4.0f, 1e-6f));
    REQUIRE_THAT(logits['a'], Catch::Matchers::WithinAbs(2.0f, 1e-6f));
    REQUIRE_THAT(logits['b'], Catch::Matchers::WithinAbs(2.0f, 1e-6f));
}

// Cohere Transcribe 2 / Nano. Exercise the same BPE merges and classification
// as the setter with a small vocabulary and synthetic logits (#659).
TEST_CASE("Cohere hotwords leave a one-letter start to the decoder", "[context_bias]") {
    const std::string marker = "\xE2\x96\x81";
    const std::vector<std::string> vocab = {marker + "G", "G", "U", "F", marker + "g", marker + "Go"};
    const std::unordered_map<std::string, int32_t> ids = {{vocab[0], 0}, {"G", 1},      {"U", 2},
                                                          {"F", 3},      {vocab[4], 4}, {vocab[5], 5}};
    Trie trie;
    CHECK(cohere_v2_hotwords::build({"GGUF", "Go"}, vocab, ids, {{marker + " G", 0}, {marker + "G o", 1}}, trie) == 2);
    MatchState st;
    std::vector<float> logits = {0, 0, 0, 0, 2, -5};
    apply_bias_ar(trie, st, logits.data(), (int)logits.size(), 3.0f, 6.0f);
    CHECK(logits[0] == 0.0f); // "▁G" must not win over "▁g" in "guten".
    CHECK(std::max_element(logits.begin(), logits.end()) == logits.begin() + 4);
    CHECK(logits[5] == -2.0f); // "▁Go" still gets the start boost.

    for (int id = 0; id < 3; ++id) {
        advance(trie, st, id);
        std::fill(logits.begin(), logits.end(), 0.0f);
        apply_bias_ar(trie, st, logits.data(), (int)logits.size(), 3.0f, 6.0f);
        CHECK(logits[id + 1] == 6.0f); // G, U, F
        CHECK(logits[0] == 0.0f);
    }
}

TEST_CASE("Cohere counts Unicode letters and numbers in SentencePiece starts", "[context_bias]") {
    using cohere_v2_hotwords::weak_start;
    CHECK(weak_start(""));
    CHECK(weak_start("\xE2\x96\x81")); // bare ▁
    CHECK(weak_start("T-"));
    CHECK(weak_start("G\xE2\x80\x94")); // em dash
    CHECK(weak_start("e\xCC\x81"));     // combining acute
    CHECK(weak_start("\xC3\xA9"));      // precomposed é
    CHECK(weak_start("\xE7\x8C\xAB"));  // 猫
    CHECK_FALSE(weak_start("A7"));
    CHECK_FALSE(weak_start("1-2"));
    CHECK_FALSE(weak_start("\xC3\xA9t"));
    CHECK_FALSE(weak_start("\xE7\x8C\xAB\xE7\x8C\xAB"));
    CHECK_FALSE(weak_start("X\xD9\xA3")); // Arabic-Indic digit three
}

TEST_CASE("Cohere byte fallback is one byte regardless of its printed spelling", "[context_bias]") {
    // Without a dedicated ▁ token, BPE encodes it as three separate bytes.
    Trie trie;
    CHECK(cohere_v2_hotwords::build({"Q"}, {"<0xE2>", "<0x96>", "<0x81>", "Q"},
                                    {{"<0xE2>", 0}, {"<0x96>", 1}, {"<0x81>", 2}, {"Q", 3}}, {}, trie) == 1);
    // A form whose pieces are absent from the vocab is not counted.
    Trie skipped;
    CHECK(cohere_v2_hotwords::build({"Z"}, {"Q"}, {{"Q", 0}}, {}, skipped) == 0);
    CHECK(skipped.empty());
    MatchState st;
    float logits[4] = {};
    apply_bias_ar(trie, st, logits, 4, 3.0f, 6.0f);
    CHECK(logits[0] == 0.0f);
    advance(trie, st, 0);
    apply_bias_ar(trie, st, logits, 4, 3.0f, 6.0f);
    CHECK(logits[1] == 6.0f);
}

TEST_CASE("Cohere applies a weak hotword weight once when it also completes a phrase", "[context_bias]") {
    const std::string marker = "\xE2\x96\x81";
    Trie trie;
    CHECK(cohere_v2_hotwords::build({"Go G^2", "G^1.5"}, {marker + "Go", marker + "G"},
                                    {{marker + "Go", 0}, {marker + "G", 1}},
                                    {{marker + " G", 0}, {marker + "G o", 1}}, trie) == 2);
    MatchState st;
    float start[2] = {};
    apply_bias_ar(trie, st, start, 2, 3.0f, 6.0f);
    CHECK(start[1] == 1.5f); // only the explicit weight
    float ctc[2] = {};
    apply_bias(trie, st, ctc, 2, 3.0f, -1);
    CHECK(ctc[1] == 0.0f); // no start boost at the root (Context-Assist #103).

    advance(trie, st, 0);
    float end[2] = {};
    apply_bias_ar(trie, st, end, 2, 3.0f, 6.0f);
    CHECK(end[1] == 6.0f + 2.0f + 1.5f);
}

TEST_CASE("apply_bias_ar preserves all matching edges and counts each endpoint once", "[context_bias]") {
    const auto trie = build_trie({"abc^2", "bc^4", "c^1"}, char_tokenize, 0.0f);
    MatchState st;
    advance(trie, st, 'a');
    advance(trie, st, 'b');
    std::vector<float> logits(256, 0.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 3.0f, 6.0f);
    CHECK(logits['c'] == (6.0f + 2.0f) + (6.0f + 4.0f) + (3.0f + 1.0f));
}
