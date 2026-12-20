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
//
// bias_window() is the same step for the windowed loop gigaam_rnnt_decode runs.
//
// Header-only, no ggml dependency.

#pragma once

#include "asr_context_bias.h"

#include <cmath>
#include <vector>

namespace core_rnnt {

// Bias a window of independent joint columns before the decode's argmax scan
// (GigaAM's windowed greedy loop, where `tok` already holds each column's
// unbiased argmax). Every column before the first emission shares one match
// state, so the whole window takes the same step; a column whose blank
// dominates is left untouched, and an empty trie changes nothing.
inline void bias_window(const core_context_bias::Trie& trie, core_context_bias::MatchState& st, float* logits,
                        int n_cols, int n_vocab, int blank_id, float boost, int* tok) {
    if (trie.empty())
        return;
    for (int c = 0; c < n_cols; c++) {
        float* lg = logits + (size_t)c * (size_t)n_vocab;
        core_context_bias::apply_bias(trie, st, lg, n_vocab, boost, blank_id);
        int best_i = 0;
        for (int v = 1; v < n_vocab; v++)
            if (lg[v] > lg[(size_t)best_i])
                best_i = v;
        tok[c] = best_i;
    }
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
    std::vector<float> logits;
    const bool hints = !trie.empty();
    core_context_bias::MatchState st;
    for (int t = 0; t < T; t++) {
        for (int sym = 0; sym < max_symbols; sym++) {
            joint(t, logits);
            const int C = (int)logits.size();
            if (hints)
                core_context_bias::apply_bias(trie, st, logits.data(), C, boost, blank_id);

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

            float sum = 0.0f;
            for (int v = 0; v < C; v++)
                sum += expf(logits[(size_t)v] - best);

            emitted.push_back({tok, t, 1.0f / sum});
            if (hints)
                core_context_bias::advance(trie, st, tok);
            on_emit(tok);
        }
    }
    return emitted;
}

} // namespace core_rnnt
