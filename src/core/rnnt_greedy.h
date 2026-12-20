// src/core/rnnt_greedy.h — greedy RNNT decode loop with the model behind callbacks.
//
// The loop is the test seam of the GigaAM greedy RNNT decode: the backend passes
// its joint and predictor steps, a test passes synthetic ones. Per frame `t` the
// loop emits up to `max_symbols` tokens; `blank` ends the frame.
//
//   joint(t, logits)  — fills `logits` (vocab size) for frame `t` at the current
//                       predictor state;
//   on_emit(tok)      — advances the predictor after a non-blank emission.
//
// Term hints: with a non-empty `trie` each step adds `apply_bias(…, boost)` to the
// logits before argmax — only continuations of a form the loop already started,
// and not when blank wins (see `apply_bias`). A non-blank emission advances the
// match; `blank` does not move it. The match state lives for one call (a form
// does not continue across calls). An empty trie leaves the logits untouched.
// The emitted token's `p` stays the model's: it comes from the unbiased logits,
// which the bias only picks between.
//
// bias_window() is the same step for the windowed loop gigaam_rnnt_decode runs.
//
// Header-only, no ggml dependency.

#pragma once

#include "asr_context_bias.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace core_rnnt {

// Bias a window of independent joint columns before the decode's argmax scan
// (GigaAM's windowed greedy loop, where `tok` already holds each column's
// unbiased argmax). Each column up to the first emission shares one match
// state; the biased column is computed in `scratch` so the caller's `logits`
// stay unbiased, and `tok[c]` takes the biased argmax. A column that
// `apply_bias` leaves alone keeps its unbiased `tok[c]`. Returns the index of
// the first non-blank column, or -1 when every column is blank; columns after
// it are not touched (the window is recomputed after the emission).
inline int bias_window(const core_context_bias::Trie& trie, core_context_bias::MatchState& st, const float* logits,
                       int n_cols, int n_vocab, int blank_id, float boost, int* tok, float* scratch) {
    if (trie.empty() || st.node == 0) {
        for (int c = 0; c < n_cols; c++)
            if (tok[c] != blank_id)
                return c;
        return -1;
    }
    for (int c = 0; c < n_cols; c++) {
        const float* lg = logits + (size_t)c * (size_t)n_vocab;
        std::memcpy(scratch, lg, sizeof(float) * (size_t)n_vocab);
        if (core_context_bias::apply_bias(trie, st, scratch, n_vocab, boost, blank_id)) {
            int best_i = 0;
            for (int v = 1; v < n_vocab; v++)
                if (scratch[v] > scratch[best_i])
                    best_i = v;
            tok[c] = best_i;
        }
        if (tok[c] != blank_id)
            return c;
    }
    return -1;
}

struct emission {
    int id;
    int t;
    float p; // softmax probability of the emitted token (confidence fields only)
};

template <class Joint, class OnEmit>
std::vector<emission> rnnt_greedy_loop(int T, int max_symbols, int blank_id, Joint&& joint, OnEmit&& on_emit,
                                       const core_context_bias::Trie& trie, float boost) {
    std::vector<emission> emitted;
    std::vector<float> logits, raw;
    const bool hints = !trie.empty();
    core_context_bias::MatchState st;
    for (int t = 0; t < T; t++) {
        for (int sym = 0; sym < max_symbols; sym++) {
            joint(t, logits);
            const int C = (int)logits.size();
            if (hints) {
                raw = logits;
                core_context_bias::apply_bias(trie, st, logits.data(), C, boost, blank_id);
            }
            const float* dist = hints ? raw.data() : logits.data();

            int tok = 0;
            float best = logits[0];
            for (int v = 1; v < C; v++) {
                if (logits[(size_t)v] > best) {
                    best = logits[(size_t)v];
                    tok = v;
                }
            }
            if (tok == blank_id)
                break;

            // p is the model's: softmax over the unbiased logits, not the biased argmax.
            float maxd = dist[0];
            for (int v = 1; v < C; v++)
                if (dist[(size_t)v] > maxd)
                    maxd = dist[(size_t)v];
            float sum = 0.0f;
            for (int v = 0; v < C; v++)
                sum += expf(dist[(size_t)v] - maxd);
            const float p = dist[tok] == maxd ? 1.0f / sum : expf(dist[tok] - maxd) / sum;

            emitted.push_back({tok, t, p});
            if (hints)
                core_context_bias::advance(trie, st, tok);
            on_emit(tok);
        }
    }
    return emitted;
}

} // namespace core_rnnt
