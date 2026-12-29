// src/core/asr_context_bias.h — CTC-WS phrase-boost trie (PLAN #98 Phase A).
//
// Aho-Corasick multi-pattern matcher over token-ID sequences. When the
// CTC/TDT decoder is scoring frame logits, the trie adds a configurable
// boost to tokens that continue an active hotword prefix match. This is
// the same "shallow fusion" approach described in NeMo's CTC-WS word
// boosting and the TurboBias paper (arxiv.org/abs/2508.07014).
//
// Usage:
//   1. Build a trie from hotword strings + a tokenizer function.
//   2. Before each frame's argmax, call apply_bias() with the current
//      trie state and the logits buffer — it adds the boost in-place.
//   3. After argmax, call advance() with the chosen token to move the
//      trie state forward (or reset on mismatch).
//
// Header-only, no ggml dependency. Pure CPU, ~200 LOC.

#pragma once

#include "crispasr_env.h" // CRISPASR_HW_BLANK_MARGIN / CRISPASR_HW_RAMP (load_tuning)

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

namespace core_context_bias {

// A single node in the Aho-Corasick trie.
struct TrieNode {
    std::unordered_map<int32_t, int> children; // token_id → child node index
    int fail = 0;                              // failure link (index into nodes[])
    float boost = 0.0f;                        // CTC endpoint boost including suffix matches
    float own_boost = 0.0f;                    // endpoint boost for just this token sequence
    int depth = 0;                             // number of tokens from root to this node
    bool weak_start = false;                   // a hotword's first token that apply_bias_ar gives no start boost
};

// UTF-8 → code points with the case folded for ASCII Latin and Cyrillic (Ё → ё,
// ё ≠ е), as in Recheo's exact term replacement. Invalid UTF-8 (byte-fallback
// pieces) gives an empty string.
inline std::u32string fold_utf8(const std::string& s) {
    std::u32string out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        size_t n = 0;
        char32_t cp = 0;
        if (c < 0x80) {
            n = 1;
            cp = c;
        } else if ((c >> 5) == 0x6) {
            n = 2;
            cp = c & 0x1F;
        } else if ((c >> 4) == 0xE) {
            n = 3;
            cp = c & 0x0F;
        } else if ((c >> 3) == 0x1E) {
            n = 4;
            cp = c & 0x07;
        } else {
            return {};
        }
        if (i + n > s.size())
            return {};
        for (size_t k = 1; k < n; k++) {
            const unsigned char d = (unsigned char)s[i + k];
            if ((d >> 6) != 0x2)
                return {};
            cp = (cp << 6) | (d & 0x3F);
        }
        if ((cp >= U'A' && cp <= U'Z') || (cp >= 0x410 && cp <= 0x42F))
            cp += 0x20;
        else if (cp == 0x401)
            cp = 0x451;
        out.push_back(cp);
        i += n;
    }
    return out;
}

// A node of the case-folded text tries (Trie::fold_case).
struct CharNode {
    std::unordered_map<char32_t, int> next;
    int depth = 0; // code points from the root
};

struct Trie {
    std::vector<TrieNode> nodes;

    // Text mode, set by fold_case(); empty `text` = ID mode.
    std::vector<CharNode> text;                  // folded text of the forms
    std::vector<CharNode> vocab_nodes;           // folded text of the vocab
    std::vector<std::vector<int32_t>> vocab_ids; // tokens whose folded text ends at a vocab node
    std::vector<std::u32string> folded;          // folded text per token ID ("" never matches)

    // Term-hint tuning, read once per set_hotwords by load_tuning() — never per
    // frame. The margin gate is on by default (the 2026-11-25 A/B winner); the
    // ramp stays off unless asked for.
    float blank_margin = 0.5f; // nat; above this the step belongs to the decoder
    float conf_margin = 0.0f;  // nat; skip a candidate more than this below the best non-blank; 0 = off
    float ramp_d = 0.0f;       // depth at which the ramp reaches `ramp_hi`; 0 = no ramp
    float ramp_hi = 1.0f;
    float ramp_lo = 1.0f;

    Trie() { nodes.emplace_back(); } // root node at index 0

    // `CRISPASR_HW_BLANK_MARGIN=<nat>` and `CRISPASR_HW_RAMP="<D>,<hi>,<lo>"`.
    // 0.5 nat is the A/B default: a step is left to the decoder only when blank
    // leads the best non-blank token by more than that, so a blank that squeaks
    // past the next token inside a word no longer shuts the hint out. `=0`
    // restores the argmax gate of the earlier pins (blank wins by any amount);
    // `=100` effectively turns the gate off. A malformed value is ignored - a
    // typo in the env never silently changes decoding.
    void load_tuning() {
        if (const char* m = crispasr_env::get("CRISPASR_HW_BLANK_MARGIN")) {
            char* end = nullptr;
            const float v = std::strtof(m, &end);
            if (end != m && v >= 0.0f)
                blank_margin = v;
        }
        float d = 0.0f, hi = 0.0f, lo = 0.0f;
        const char* r = crispasr_env::get("CRISPASR_HW_RAMP");
        if (r && std::sscanf(r, "%f,%f,%f", &d, &hi, &lo) == 3 && d > 2.0f && lo >= 0.0f && hi >= lo) {
            ramp_d = d;
            ramp_hi = hi;
            ramp_lo = lo;
        }
    }

    // Boost multiplier at match depth `d` (code points): `ramp_lo` at d == 2,
    // `ramp_hi` from d >= `ramp_d`, linear in between. 1 without a ramp.
    float depth_factor(int d) const {
        if (ramp_d <= 0.0f)
            return 1.0f;
        if (d >= ramp_d)
            return ramp_hi;
        if (d <= 2)
            return ramp_lo;
        return ramp_lo + (ramp_hi - ramp_lo) * (float)(d - 2) / (ramp_d - 2.0f);
    }

    // Insert a hotword as a sequence of token IDs with a given boost score.
    void insert(const std::vector<int32_t>& token_ids, float boost) {
        int cur = 0;
        for (int32_t tid : token_ids) {
            auto it = nodes[cur].children.find(tid);
            if (it == nodes[cur].children.end()) {
                int next = (int)nodes.size();
                nodes[cur].children[tid] = next;
                nodes.emplace_back();
                nodes.back().depth = nodes[cur].depth + 1;
                cur = next;
            } else {
                cur = it->second;
            }
        }
        nodes[cur].own_boost += boost; // accumulate if duplicate
        nodes[cur].boost = nodes[cur].own_boost;
    }

    // Build Aho-Corasick failure links. Must be called after all inserts
    // and before any matching.
    void build_failure_links() {
        std::queue<int> q;
        // Root's children fail to root
        for (auto& [tid, child] : nodes[0].children) {
            nodes[child].fail = 0;
            q.push(child);
        }
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            for (auto& [tid, v] : nodes[u].children) {
                int f = nodes[u].fail;
                while (f != 0 && nodes[f].children.find(tid) == nodes[f].children.end())
                    f = nodes[f].fail;
                auto it = nodes[f].children.find(tid);
                nodes[v].fail = (it != nodes[f].children.end() && it->second != v) ? it->second : 0;
                // Propagate boost from suffix matches
                nodes[v].boost = nodes[v].own_boost + nodes[nodes[v].fail].boost;
                q.push(v);
            }
        }
    }

    // Switch to text mode (Context-Assist #104). Call after all inserts. The
    // match then runs over the case-folded text of the forms: after the decoder
    // started a form, every vocab token whose folded text continues it is
    // boosted, whatever its case and however the text is split into tokens.
    // In ID mode a form spelled `Сре` (▁С ре) pulled a decoder that spells
    // `▁С Р Е` onto `ре` — off its own spelling and, on a character-level
    // vocab, into a merged word ("Сренженер"). The spelling stays the
    // decoder's; the exact replacement downstream restores the display form.
    // So every continuation gets the same boost, with no endpoint bonus: a bonus
    // for the token that ends the form at once (`ре`) again outweighs the
    // decoder's own shorter step (`Р`).
    // `<…>` pieces and `skip_id` (blank / EOS) never match.
    // ponytail: no failure links in text mode — a match that breaks restarts
    // at the root on the same token; add suffix links if overlapping forms
    // ("ab", "bc") turn out to matter.
    void fold_case(const std::vector<std::string>& id_to_token, int32_t skip_id) {
        text.assign(1, {});
        vocab_nodes.assign(1, {});
        vocab_ids.assign(1, {});
        folded.assign(id_to_token.size(), {});
        for (int32_t id = 0; id < (int32_t)id_to_token.size(); id++) {
            const auto& p = id_to_token[(size_t)id];
            if (id == skip_id || (p.size() >= 2 && p.front() == '<' && p.back() == '>'))
                continue;
            folded[(size_t)id] = fold_utf8(p);
            int cur = 0;
            for (char32_t c : folded[(size_t)id])
                cur = child(vocab_nodes, cur, c, &vocab_ids);
            if (cur != 0)
                vocab_ids[(size_t)cur].push_back(id);
        }
        std::vector<std::pair<int, int>> stack{{0, 0}}; // (ID node, text node)
        while (!stack.empty()) {
            const auto [id_node, text_node] = stack.back();
            stack.pop_back();
            for (const auto& [tid, id_child] : nodes[(size_t)id_node].children) {
                if (tid < 0 || tid >= (int32_t)folded.size() || folded[(size_t)tid].empty())
                    continue;
                int cur = text_node;
                for (char32_t c : folded[(size_t)tid])
                    cur = child(text, cur, c, nullptr);
                stack.push_back({id_child, cur});
            }
        }
    }

    bool text_mode() const { return !text.empty(); }
    bool empty() const { return nodes.size() <= 1; }

  private:
    static int child(std::vector<CharNode>& t, int cur, char32_t c, std::vector<std::vector<int32_t>>* ids) {
        const auto it = t[(size_t)cur].next.find(c);
        if (it != t[(size_t)cur].next.end())
            return it->second;
        const int next = (int)t.size();
        const int depth = t[(size_t)cur].depth + 1;
        t[(size_t)cur].next[c] = next;
        t.emplace_back();
        t.back().depth = depth;
        if (ids)
            ids->emplace_back();
        return next;
    }
};

// Runtime state for one ongoing decode. One per utterance.
struct MatchState {
    int node = 0; // current position in the trie (0 = root)

    void reset() { node = 0; }
};

// Advance the match state by one emitted token. Call this AFTER argmax
// with the chosen token_id to update the trie position.
inline void advance(const Trie& trie, MatchState& st, int32_t token_id) {
    if (trie.text_mode()) {
        // Continue the match by the token's folded text, else start over at the root.
        static const std::u32string none;
        const auto& f = token_id >= 0 && token_id < (int32_t)trie.folded.size() ? trie.folded[(size_t)token_id] : none;
        const auto walk = [&](int from) {
            int cur = from;
            for (char32_t c : f) {
                const auto it = trie.text[(size_t)cur].next.find(c);
                if (it == trie.text[(size_t)cur].next.end())
                    return 0;
                cur = it->second;
            }
            return cur;
        };
        st.node = f.empty() ? 0 : walk(st.node);
        if (st.node == 0 && !f.empty())
            st.node = walk(0);
        return;
    }
    int cur = st.node;
    while (cur != 0 && trie.nodes[cur].children.find(token_id) == trie.nodes[cur].children.end())
        cur = trie.nodes[cur].fail;
    auto it = trie.nodes[cur].children.find(token_id);
    st.node = (it != trie.nodes[cur].children.end()) ? it->second : 0;
}

// True when the step must be left to the decoder untouched: blank leads the
// best non-blank token by more than `trie.blank_margin`. A pause lets blank win
// by a lot and only such a lead closes the door; a blank that squeaks past the
// next token inside a word still gives the hint its chance. `blank_margin = 0`
// is the old argmax rule. `blank_id < 0` (canary, tests) has no gate at all.
inline bool blank_dominates(const Trie& trie, const float* logits, int n_vocab, int blank_id) {
    if (blank_id < 0 || blank_id >= n_vocab || n_vocab < 2)
        return false;
    float best = logits[blank_id == 0 ? 1 : 0];
    for (int v = 0; v < n_vocab; v++)
        if (v != blank_id && logits[v] > best)
            best = logits[v];
    return logits[blank_id] - best > trie.blank_margin;
}

// Apply bias to logits for the current frame. For each token_id that
// continues the current match (from the current node or any suffix via
// failure links), add `boost` to logits[token_id].
//
// This is the "shallow fusion" step, with two limits (Context-Assist #103):
//   - No start boost. Children of the root are never boosted: a hint helps
//     the decoder finish a hotword it started on its own, it does not start
//     one. Boosting first tokens on every frame (often single letters, ▁S,
//     ▁П, or common starts like ▁Про) pulled fillers, pauses and ordinary
//     words into hotword starts, and the predictor finished them with
//     training-data prompts ("Субтитры делал …", "Продолжение следует…").
//   - Blank gate. When blank_dominates() holds, the step is left untouched: the
//     bias picks between words, it never turns a pause into a word. -1
//     disables the gate.
// A hotword of a single token therefore gets no boost at all.
// Text mode (fold_case): the same limits over the folded text — a token gets
// `default_boost × depth_factor(d)` when its whole text continues a form from
// the current match (no endpoint bonus); a form started only by a lone "▁" is
// not started at all.
// Returns true when any logit changed; false is a no-op (empty trie, root
// state, a blank-dominated step, text depth < 2, or no matching token).
inline bool apply_bias(const Trie& trie, const MatchState& st, float* logits, int n_vocab, float default_boost,
                       int blank_id) {
    if (trie.empty() || st.node == 0)
        return false;
    if (blank_dominates(trie, logits, n_vocab, blank_id))
        return false;

    // Confidence-margin gate: a continuation candidate farther than
    // `conf_margin` below the best non-blank logit is left untouched. Computed
    // once from the caller's logits, before any boost lands. `conf_margin = 0`
    // (or an invalid blank / too small vocab) disables the gate.
    const bool margin_gate = trie.conf_margin > 0.0f && n_vocab >= 2 && blank_id >= 0 && blank_id < n_vocab;
    float best_nonblank = 0.0f;
    if (margin_gate) {
        best_nonblank = logits[blank_id == 0 ? 1 : 0];
        for (int v = 0; v < n_vocab; v++)
            if (v != blank_id && logits[v] > best_nonblank)
                best_nonblank = logits[v];
    }
    const auto gated = [&](int32_t id) { return margin_gate && best_nonblank - logits[id] > trie.conf_margin; };

    if (trie.text_mode()) {
        const int depth = trie.text[(size_t)st.node].depth;
        if (depth < 2)
            return false;
        const float boost = default_boost * trie.depth_factor(depth);
        bool changed = false;
        // Walk the form text and the vocab text together; every vocab token met
        // on the way continues the form. Each token is reached once.
        std::vector<std::pair<int, int>> stack{{st.node, 0}}; // (text node, vocab node)
        while (!stack.empty()) {
            const auto [t, v] = stack.back();
            stack.pop_back();
            for (const auto& [c, t_child] : trie.text[(size_t)t].next) {
                const auto it = trie.vocab_nodes[(size_t)v].next.find(c);
                if (it == trie.vocab_nodes[(size_t)v].next.end())
                    continue;
                for (int32_t id : trie.vocab_ids[(size_t)it->second]) {
                    if (id >= 0 && id < n_vocab) {
                        if (gated(id))
                            continue;
                        logits[id] += boost;
                        changed = changed || boost != 0.0f;
                    }
                }
                stack.push_back({t_child, it->second});
            }
        }
        return changed;
    }

    bool changed = false;
    // Walk from the current node down the failure chain; the root is not boosted.
    for (int cur = st.node; cur != 0; cur = trie.nodes[cur].fail) {
        for (const auto& [tid, child_idx] : trie.nodes[cur].children) {
            if (tid >= 0 && tid < n_vocab) {
                if (gated(tid))
                    continue;
                // Boost = default_boost (for prefix continuation) + the endpoint boost of
                // this child alone: the loop already visits suffix matches itself, and the
                // aggregate `boost` would count them a second time.
                float b = default_boost;
                if (trie.nodes[child_idx].own_boost > 0.0f)
                    b += trie.nodes[child_idx].own_boost;
                logits[tid] += b;
                changed = changed || b != 0.0f;
            }
        }
    }
    return changed;
}

// The autoregressive variant (cohere_v2's greedy decoding): `start_boost` on
// the tokens that start a hotword (children of the root), `continue_boost` on
// the tokens that continue one already started (children of any deeper node
// on the current state's failure chain), plus the child's own endpoint boost
// (`word^weight`). A token reachable from several nodes on the chain gets each
// bonus. apply_bias's single bonus for every step measured worse for an
// autoregressive decoder: too small and a started hotword is abandoned, too
// large and the decoder loops on the first token of one. A first token marked
// `weak_start` gets no start boost (only its endpoint boost); the decoder can
// still write it on its own, and the continue boost takes over from there.
inline void apply_bias_ar(const Trie& trie, const MatchState& st, float* logits, int n_vocab, float start_boost,
                          float continue_boost) {
    if (trie.empty())
        return;
    for (int cur = st.node;; cur = trie.nodes[cur].fail) {
        for (const auto& [tid, child_idx] : trie.nodes[cur].children) {
            if (tid < 0 || tid >= n_vocab)
                continue;
            const TrieNode& child = trie.nodes[child_idx];
            const float b = cur != 0 ? continue_boost : child.weak_start ? 0.0f : start_boost;
            // This loop visits suffix matches itself. The CTC aggregate would count them again.
            logits[tid] += b + child.own_boost;
        }
        if (cur == 0)
            break;
    }
}

// Convenience: build a trie from a list of hotword strings using a
// tokenizer function. The tokenizer converts a string to token IDs.
using Tokenizer = std::function<std::vector<int32_t>(const std::string&)>;

inline Trie build_trie(const std::vector<std::string>& hotwords, const Tokenizer& tokenize,
                       float boost_per_word = 2.0f, int* n_inserted = nullptr) {
    Trie trie;
    int inserted = 0;
    for (const auto& hw : hotwords) {
        if (hw.empty())
            continue;
        // Parse optional boost suffix: "word^5.0"
        float boost = boost_per_word;
        std::string word = hw;
        auto caret = hw.rfind('^');
        if (caret != std::string::npos && caret + 1 < hw.size()) {
            try {
                boost = std::stof(hw.substr(caret + 1));
                word = hw.substr(0, caret);
            } catch (...) {
                // Not a valid float suffix, treat the whole thing as the word
            }
        }
        auto ids = tokenize(word);
        if (!ids.empty()) {
            trie.insert(ids, boost);
            inserted++;
        }
    }
    trie.build_failure_links();
    if (n_inserted)
        *n_inserted = inserted;
    return trie;
}

// Form → SentencePiece token IDs: "▁" + the form with each run of spaces/tabs
// turned into one "▁"; greedy longest match against the vocab. Pieces of the
// form `<…>` (<unk>, byte fallback) and `blank_id` never match. Returns an empty
// vector when the vocab does not cover the whole form, or when the first piece
// is a lone "▁" (it would boost the word separator on every step): a form goes
// into the trie whole or not at all. Case is kept as is.
inline std::vector<int32_t> tokenize_spm_form(const std::vector<std::string>& id_to_token, int32_t blank_id,
                                              const std::string& form) {
    static const std::string kSep = "\xE2\x96\x81"; // U+2581 ▁
    std::string s = kSep;
    bool space = false;
    for (char c : form) {
        if (c == ' ' || c == '\t') {
            space = true;
            continue;
        }
        if (space && s.size() > kSep.size())
            s += kSep;
        space = false;
        s += c;
    }
    if (s.size() == kSep.size())
        return {};

    std::vector<int32_t> ids;
    for (size_t pos = 0; pos < s.size();) {
        size_t best_len = 0;
        int32_t best_id = -1;
        for (int32_t i = 0; i < (int32_t)id_to_token.size(); i++) {
            const auto& p = id_to_token[i];
            if (i == blank_id || p.size() <= best_len)
                continue;
            if (p.size() >= 2 && p.front() == '<' && p.back() == '>')
                continue;
            if (s.compare(pos, p.size(), p) == 0) {
                best_len = p.size();
                best_id = i;
            }
        }
        if (best_id < 0)
            return {};
        ids.push_back(best_id);
        pos += best_len;
    }
    if (id_to_token[ids[0]] == kSep)
        return {};
    return ids;
}

// Parse a comma-separated hotword string into a vector.
inline std::vector<std::string> parse_hotwords(const std::string& s) {
    std::vector<std::string> result;
    if (s.empty())
        return result;
    size_t start = 0;
    while (start < s.size()) {
        size_t end = s.find(',', start);
        if (end == std::string::npos)
            end = s.size();
        // Trim whitespace
        size_t a = start, b = end;
        while (a < b && (s[a] == ' ' || s[a] == '\t'))
            a++;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t'))
            b--;
        if (b > a)
            result.push_back(s.substr(a, b - a));
        start = end + 1;
    }
    return result;
}

} // namespace core_context_bias
