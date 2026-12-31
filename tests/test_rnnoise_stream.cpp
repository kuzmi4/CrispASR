// tests/test_rnnoise_stream.cpp — Context-Assist: stateful streaming RNNoise
// through the public crispasr_enhance_rnnoise_stream_* C ABI in
// include/crispasr_session.h. Model-free: no GGUF, no files.
//
// Covers chunk invariance (one call vs 4000/160/uneven chunks), exact total
// length over process+flush, the flush tail, finite output on silence and
// noise, boundary continuity at a non-frame split, independent handles, the
// output-capacity contract, invalid arguments, and equivalence with the
// unchanged batch API for a single-chunk stream.

#include <catch2/catch_test_macros.hpp>
#include "crispasr_session.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int32_t kSampleRate = 16000;
constexpr float kTolerance = 1e-6f;
constexpr int32_t kMaxStreamOutExtra = 159; // emit bound: n_samples + 159

std::vector<float> make_tone(int n, float freq = 440.0f, float amp = 0.25f) {
    std::vector<float> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        v[static_cast<size_t>(i)] =
            amp * std::sin(2.0f * 3.14159265358979f * freq * static_cast<float>(i) / static_cast<float>(kSampleRate));
    }
    return v;
}

std::vector<float> make_noise(int n) {
    std::vector<float> v(static_cast<size_t>(n));
    uint32_t state = 0x12345678u;
    for (int i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        v[static_cast<size_t>(i)] = static_cast<float>(state >> 8) / 8388608.0f - 1.0f; // [-1, 1)
    }
    return v;
}

struct StreamResult {
    std::vector<float> out;
    std::vector<int32_t> emitted;
    int32_t flush_emitted = 0;
};

// Feeds `in` with the repeating chunk pattern, collecting every emitted sample,
// then flushes. Every handle is freed before returning.
StreamResult run_stream(const std::vector<float>& in, const std::vector<int32_t>& chunks) {
    StreamResult r;
    crispasr_enhance_rnnoise_stream* s = crispasr_enhance_rnnoise_stream_new();
    REQUIRE(s != nullptr);
    r.out.reserve(in.size());
    std::vector<float> buf(in.size() + 512);
    size_t off = 0;
    size_t ci = 0;
    while (off < in.size()) {
        int32_t n = chunks[ci % chunks.size()];
        ++ci;
        if (n <= 0)
            n = 1;
        if (off + static_cast<size_t>(n) > in.size())
            n = static_cast<int32_t>(in.size() - off);
        const int32_t got = crispasr_enhance_rnnoise_stream_process(
            s, in.data() + off, n, buf.data(), static_cast<int32_t>(buf.size()));
        REQUIRE(got >= 0);
        REQUIRE(got <= n + kMaxStreamOutExtra);
        r.emitted.push_back(got);
        r.out.insert(r.out.end(), buf.begin(), buf.begin() + got);
        off += static_cast<size_t>(n);
    }
    const int32_t f = crispasr_enhance_rnnoise_stream_flush(s, buf.data(), static_cast<int32_t>(buf.size()));
    REQUIRE(f >= 0);
    REQUIRE(f <= kMaxStreamOutExtra);
    r.flush_emitted = f;
    r.out.insert(r.out.end(), buf.begin(), buf.begin() + f);
    crispasr_enhance_rnnoise_stream_free(s);
    return r;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

bool rnnoise_available() {
    crispasr_enhance_rnnoise_stream* s = crispasr_enhance_rnnoise_stream_new();
    if (s == nullptr)
        return false;
    crispasr_enhance_rnnoise_stream_free(s);
    return true;
}

} // namespace

TEST_CASE("rnnoise stream: chunk invariance and exact total length", "[rnnoise_stream]") {
    if (!rnnoise_available())
        SKIP("RNNoise not compiled in this build");

    const std::vector<float> input = make_tone(8000);
    const StreamResult one = run_stream(input, {8000});
    const StreamResult c4000 = run_stream(input, {4000});
    const StreamResult c160 = run_stream(input, {160});
    const StreamResult uneven = run_stream(input, {1, 7, 13, 161, 320, 999, 37, 255});

    REQUIRE(one.out.size() == input.size());
    REQUIRE(c4000.out.size() == input.size());
    REQUIRE(c160.out.size() == input.size());
    REQUIRE(uneven.out.size() == input.size());
    REQUIRE(one.flush_emitted == 0);

    REQUIRE(max_abs_diff(one.out, c4000.out) <= kTolerance);
    REQUIRE(max_abs_diff(one.out, c160.out) <= kTolerance);
    REQUIRE(max_abs_diff(one.out, uneven.out) <= kTolerance);
}

TEST_CASE("rnnoise stream: flush tail and total length", "[rnnoise_stream]") {
    if (!rnnoise_available())
        SKIP("RNNoise not compiled in this build");

    const int lengths[] = {0, 1, 5, 159, 160, 161, 319, 320, 350, 4000};
    for (int n : lengths) {
        const std::vector<float> in = make_tone(n);
        const StreamResult r = run_stream(in, {100});
        REQUIRE(r.out.size() == static_cast<size_t>(n));
        const size_t process_total = r.out.size() - static_cast<size_t>(r.flush_emitted);
        REQUIRE(process_total == static_cast<size_t>(160 * (n / 160)));
        REQUIRE(r.flush_emitted == n % 160);
        for (float v : r.out)
            REQUIRE(std::isfinite(v));
    }

    // 350 samples in 100/100/100/50 chunks: the output drains as complete
    // 160-sample frames (0, 160, 0, 160) and flush emits the remaining 30.
    const StreamResult split = run_stream(make_tone(350), {100, 100, 100, 50});
    REQUIRE(split.emitted == std::vector<int32_t>({0, 160, 0, 160}));
    REQUIRE(split.flush_emitted == 30);
    REQUIRE(split.out.size() == 350);
}

TEST_CASE("rnnoise stream: boundary continuity at a non-frame split", "[rnnoise_stream]") {
    if (!rnnoise_available())
        SKIP("RNNoise not compiled in this build");

    const std::vector<float> input = make_tone(4800);
    const StreamResult one = run_stream(input, {4800});
    const StreamResult split = run_stream(input, {2350, 2450});
    REQUIRE(split.out.size() == input.size());
    REQUIRE(max_abs_diff(one.out, split.out) <= kTolerance);

    // The first chunk (2350 = 14 full frames + 110) emits 2240 samples, so the
    // output concatenation joint sits at 2240. No step at or around the joint
    // may exceed the stream's ordinary sample-to-sample step.
    float max_step = 0.0f;
    for (size_t i = 1; i < split.out.size(); ++i)
        max_step = std::max(max_step, std::fabs(split.out[i] - split.out[i - 1]));
    const float join_step = std::fabs(split.out[2240] - split.out[2239]);
    INFO("max_step=" << max_step << " join_step=" << join_step);
    REQUIRE(max_step <= 0.2f);
    REQUIRE(join_step <= max_step);
}

TEST_CASE("rnnoise stream: finite output on silence and noise", "[rnnoise_stream]") {
    if (!rnnoise_available())
        SKIP("RNNoise not compiled in this build");

    const std::vector<float> silence(4000, 0.0f);
    const StreamResult z = run_stream(silence, {130});
    REQUIRE(z.out.size() == silence.size());
    for (float v : z.out) {
        REQUIRE(std::isfinite(v));
        REQUIRE(std::fabs(v) <= 1e-3f);
    }

    const std::vector<float> noise = make_noise(8000);
    const StreamResult nr = run_stream(noise, {37});
    REQUIRE(nr.out.size() == noise.size());
    for (float v : nr.out) {
        REQUIRE(std::isfinite(v));
        REQUIRE(std::fabs(v) <= 2.0f);
    }
}

TEST_CASE("rnnoise stream: handles are independent", "[rnnoise_stream]") {
    if (!rnnoise_available())
        SKIP("RNNoise not compiled in this build");

    const std::vector<float> a = make_tone(2000, 440.0f, 0.25f);
    const std::vector<float> b = make_tone(2000, 880.0f, 0.4f);
    const StreamResult ref_a = run_stream(a, {500});
    const StreamResult ref_b = run_stream(b, {500});

    crispasr_enhance_rnnoise_stream* sa = crispasr_enhance_rnnoise_stream_new();
    crispasr_enhance_rnnoise_stream* sb = crispasr_enhance_rnnoise_stream_new();
    REQUIRE(sa != nullptr);
    REQUIRE(sb != nullptr);
    std::vector<float> oa;
    std::vector<float> ob;
    std::vector<float> buf(2600);
    for (int off = 0; off < 2000; off += 500) {
        const int n = std::min(500, 2000 - off);
        const int32_t ga = crispasr_enhance_rnnoise_stream_process(sa, a.data() + off, n, buf.data(), 2600);
        REQUIRE(ga >= 0);
        oa.insert(oa.end(), buf.begin(), buf.begin() + ga);
        const int32_t gb = crispasr_enhance_rnnoise_stream_process(sb, b.data() + off, n, buf.data(), 2600);
        REQUIRE(gb >= 0);
        ob.insert(ob.end(), buf.begin(), buf.begin() + gb);
    }
    const int32_t fa = crispasr_enhance_rnnoise_stream_flush(sa, buf.data(), 2600);
    REQUIRE(fa >= 0);
    oa.insert(oa.end(), buf.begin(), buf.begin() + fa);
    const int32_t fb = crispasr_enhance_rnnoise_stream_flush(sb, buf.data(), 2600);
    REQUIRE(fb >= 0);
    ob.insert(ob.end(), buf.begin(), buf.begin() + fb);
    crispasr_enhance_rnnoise_stream_free(sa);
    crispasr_enhance_rnnoise_stream_free(sb);

    REQUIRE(max_abs_diff(oa, ref_a.out) <= kTolerance);
    REQUIRE(max_abs_diff(ob, ref_b.out) <= kTolerance);
    REQUIRE(max_abs_diff(oa, ob) > 1e-3f); // different inputs stayed different
}

TEST_CASE("rnnoise stream: invalid arguments and output-capacity contract", "[rnnoise_stream]") {
    if (!rnnoise_available())
        SKIP("RNNoise not compiled in this build");

    crispasr_enhance_rnnoise_stream_free(nullptr); // no-op
    REQUIRE(crispasr_enhance_rnnoise_stream_process(nullptr, nullptr, 0, nullptr, 0) == -1);
    REQUIRE(crispasr_enhance_rnnoise_stream_flush(nullptr, nullptr, 0) == -1);

    crispasr_enhance_rnnoise_stream* s = crispasr_enhance_rnnoise_stream_new();
    REQUIRE(s != nullptr);
    const std::vector<float> in = make_tone(400);
    std::vector<float> out(600, -7.0f);

    REQUIRE(crispasr_enhance_rnnoise_stream_process(s, nullptr, 10, out.data(), 600) == -1);
    REQUIRE(crispasr_enhance_rnnoise_stream_process(s, in.data(), -1, out.data(), 600) == -1);
    REQUIRE(crispasr_enhance_rnnoise_stream_process(s, in.data(), CRISPASR_ENHANCE_RNNOISE_STREAM_MAX_SAMPLES + 1,
                                                    out.data(), 600) == -1);
    REQUIRE(crispasr_enhance_rnnoise_stream_process(s, in.data(), 10, out.data(), -1) == -1);
    REQUIRE(crispasr_enhance_rnnoise_stream_process(s, in.data(), 10, nullptr, 600) == -1);
    // n_samples == 0 is a no-op even with NULL pointers.
    REQUIRE(crispasr_enhance_rnnoise_stream_process(s, nullptr, 0, nullptr, 0) == 0);

    // out_cap too small: -2, handle unchanged, retry succeeds.
    const std::vector<float> sentinel = out;
    REQUIRE(crispasr_enhance_rnnoise_stream_process(s, in.data(), 160, out.data(), 159) == -2);
    REQUIRE(out == sentinel);
    REQUIRE(crispasr_enhance_rnnoise_stream_process(s, in.data(), 160, out.data(), 160) == 160);
    for (size_t i = 0; i < 160; ++i)
        REQUIRE(std::isfinite(out[i]));

    // 80 more inputs (total 240) complete no frame: process emits 0, flush
    // emits 240 % 160 == 80.
    REQUIRE(crispasr_enhance_rnnoise_stream_process(s, in.data(), 80, out.data(), 80) == 0);
    std::fill(out.begin(), out.end(), -7.0f);
    REQUIRE(crispasr_enhance_rnnoise_stream_flush(s, out.data(), 79) == -2);
    REQUIRE(out.front() == -7.0f);
    REQUIRE(crispasr_enhance_rnnoise_stream_flush(s, nullptr, 0) == -2);
    REQUIRE(crispasr_enhance_rnnoise_stream_flush(s, out.data(), 160) == 80);
    for (int i = 0; i < 80; ++i)
        REQUIRE(std::isfinite(out[i]));
    REQUIRE(crispasr_enhance_rnnoise_stream_flush(s, out.data(), 160) == 0); // idempotent
    REQUIRE(crispasr_enhance_rnnoise_stream_process(s, in.data(), 10, out.data(), 160) == -1);
    crispasr_enhance_rnnoise_stream_free(s);

    // Exact frame multiple and empty stream: flush emits 0.
    crispasr_enhance_rnnoise_stream* t = crispasr_enhance_rnnoise_stream_new();
    REQUIRE(t != nullptr);
    REQUIRE(crispasr_enhance_rnnoise_stream_flush(t, nullptr, 0) == 0);
    crispasr_enhance_rnnoise_stream* u = crispasr_enhance_rnnoise_stream_new();
    REQUIRE(u != nullptr);
    REQUIRE(crispasr_enhance_rnnoise_stream_process(u, in.data(), 160, out.data(), 600) == 160);
    REQUIRE(crispasr_enhance_rnnoise_stream_flush(u, nullptr, 0) == 0);
    crispasr_enhance_rnnoise_stream_free(t);
    crispasr_enhance_rnnoise_stream_free(u);
}

TEST_CASE("rnnoise stream: one-shot stream matches the batch API", "[rnnoise_stream]") {
    if (!rnnoise_available())
        SKIP("RNNoise not compiled in this build");

    std::vector<float> input = make_tone(4000);
    const std::vector<float> noise = make_noise(4000);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] += 0.1f * noise[i];

    std::vector<float> batch(input.size(), 0.0f);
    REQUIRE(crispasr_enhance_audio_rnnoise(input.data(), static_cast<int32_t>(input.size()), batch.data(),
                                           static_cast<int32_t>(batch.size())) == 0);
    const StreamResult streamed = run_stream(input, {4000});
    REQUIRE(streamed.out.size() == input.size());
    REQUIRE(max_abs_diff(streamed.out, batch) <= kTolerance);
}
