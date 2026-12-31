// crispasr_enhance.cpp — RNNoise-based audio enhancement for the
// transcribe pre-step. Same shape as crispasr_lid.cpp: consume PCM
// → produce PCM. State is allocated and freed per call so multiple
// worker isolates can run enhancement concurrently without coordination.

#include "crispasr_enhance.h"

extern "C" {
#include "rnnoise/rnnoise.h"
}

// miniaudio's IMPLEMENTATION symbols live in crispasr_audio.cpp;
// here we just want the header declarations for ma_resampler_*.
#include "miniaudio.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {

constexpr int kRnnoiseFrameSize = 480;    // samples per RNNoise frame @ 48 kHz
constexpr int kInputSampleRate = 16000;   // ASR-canonical rate
constexpr int kRnnoiseSampleRate = 48000; // RNNoise internal rate
constexpr float kRnnoiseScale = 32768.0f; // classic rnnoise wants short-range floats

// Reserve both the resampler tail and the padding addition before multiplying.
// The int bound covers frame-count casts, padding arithmetic and loop offsets;
// max_size also covers float-byte/address-space limits on 32-bit hosts.
int rnnoise_max_input_samples(size_t max_buffer_samples) {
    const size_t max_count = std::min(max_buffer_samples, static_cast<size_t>(std::numeric_limits<int>::max()));
    constexpr size_t headroom = 2 * kRnnoiseFrameSize - 1;
    return max_count < headroom ? 0 : static_cast<int>((max_count - headroom) / 3);
}

bool enhance_rnnoise(const float* in_samples, int n_samples, float* out_samples, bool verbose) {
    if (in_samples == nullptr || out_samples == nullptr || n_samples <= 0) {
        if (verbose)
            std::fprintf(stderr, "[enhance] invalid args\n");
        return false;
    }

    if (n_samples > rnnoise_max_input_samples(std::vector<float>().max_size())) {
        if (verbose)
            std::fprintf(stderr, "[enhance] input too large for RNNoise buffers\n");
        return false;
    }

    // ---- 16 kHz -> 48 kHz upsample ----
    ma_resampler_config up_cfg = ma_resampler_config_init(ma_format_f32, /*channels=*/1, kInputSampleRate,
                                                          kRnnoiseSampleRate, ma_resample_algorithm_linear);
    ma_resampler up;
    if (ma_resampler_init(&up_cfg, NULL, &up) != MA_SUCCESS) {
        if (verbose)
            std::fprintf(stderr, "[enhance] upsampler init failed\n");
        return false;
    }

    // Worst-case output count for 3x upsample plus headroom for the
    // resampler's internal filter tail.
    const size_t up_cap = static_cast<size_t>(n_samples) * 3 + kRnnoiseFrameSize;
    std::vector<float> up_buf(up_cap, 0.0f);

    ma_uint64 frames_in = static_cast<ma_uint64>(n_samples);
    ma_uint64 frames_out = up_cap;
    ma_result rc = ma_resampler_process_pcm_frames(&up, in_samples, &frames_in, up_buf.data(), &frames_out);
    ma_resampler_uninit(&up, NULL);
    if (rc != MA_SUCCESS) {
        if (verbose)
            std::fprintf(stderr, "[enhance] upsample failed (rc=%d)\n", (int)rc);
        return false;
    }

    int up_count = static_cast<int>(frames_out);
    // Pad to a multiple of RNNoise's frame size so the frame loop
    // doesn't lose the tail. The padding is zero so it doesn't
    // affect downsampled output content.
    int padded = ((up_count + kRnnoiseFrameSize - 1) / kRnnoiseFrameSize) * kRnnoiseFrameSize;
    if (padded > static_cast<int>(up_buf.size()))
        up_buf.resize(padded, 0.0f);

    // ---- scale [-1, 1] -> [-32768, 32767] ----
    for (int i = 0; i < up_count; ++i)
        up_buf[i] *= kRnnoiseScale;

    // ---- RNNoise frame loop ----
    DenoiseState* st = rnnoise_create(NULL);
    if (st == nullptr) {
        if (verbose)
            std::fprintf(stderr, "[enhance] rnnoise_create failed\n");
        return false;
    }
    float frame[kRnnoiseFrameSize];
    for (int off = 0; off < padded; off += kRnnoiseFrameSize) {
        std::memcpy(frame, up_buf.data() + off, kRnnoiseFrameSize * sizeof(float));
        rnnoise_process_frame(st, frame, frame);
        std::memcpy(up_buf.data() + off, frame, kRnnoiseFrameSize * sizeof(float));
    }
    rnnoise_destroy(st);

    // ---- scale back to [-1, 1] ----
    for (int i = 0; i < padded; ++i)
        up_buf[i] /= kRnnoiseScale;

    // ---- 48 kHz -> 16 kHz downsample ----
    ma_resampler_config down_cfg = ma_resampler_config_init(ma_format_f32, /*channels=*/1, kRnnoiseSampleRate,
                                                            kInputSampleRate, ma_resample_algorithm_linear);
    ma_resampler down;
    if (ma_resampler_init(&down_cfg, NULL, &down) != MA_SUCCESS) {
        if (verbose)
            std::fprintf(stderr, "[enhance] downsampler init failed\n");
        return false;
    }

    std::vector<float> down_buf(static_cast<size_t>(n_samples) + 64, 0.0f);
    ma_uint64 dn_in = static_cast<ma_uint64>(padded);
    ma_uint64 dn_out = down_buf.size();
    rc = ma_resampler_process_pcm_frames(&down, up_buf.data(), &dn_in, down_buf.data(), &dn_out);
    ma_resampler_uninit(&down, NULL);
    if (rc != MA_SUCCESS) {
        if (verbose)
            std::fprintf(stderr, "[enhance] downsample failed (rc=%d)\n", (int)rc);
        return false;
    }

    // Caller expects exactly n_samples written. Pad with zero if
    // resampler under-produced (it can drop a couple of frames as
    // internal filter delay).
    int produced = static_cast<int>(dn_out);
    int copy = std::min(n_samples, produced);
    std::memcpy(out_samples, down_buf.data(), copy * sizeof(float));
    if (copy < n_samples) {
        std::memset(out_samples + copy, 0, (n_samples - copy) * sizeof(float));
    }
    return true;
}

} // namespace

bool crispasr_enhance_audio(const float* in_samples, int n_samples, float* out_samples,
                            const CrispasrEnhanceOptions& opts) {
    switch (opts.method) {
    case CrispasrEnhanceMethod::Rnnoise:
        return enhance_rnnoise(in_samples, n_samples, out_samples, opts.verbose);
    }
    return false;
}

// ---------------------------------------------------------------------------
// Stateful streaming RNNoise (Context-Assist): one persistent 16 kHz <-> 48 kHz
// resampler pair and one persistent DenoiseState per handle. The batch path
// above is untouched.
//
// 16 kHz input is upsampled 3x to 48 kHz; every 160 input samples complete one
// 480-sample RNNoise frame on the absolute stream timeline (never restarted at
// a chunk boundary), and each denoised 480-sample frame downsamples to exactly
// 160 output samples. Chunking therefore cannot move a frame boundary: the
// concatenated process()+flush() output is the same sequence for any chunking.
// ---------------------------------------------------------------------------

namespace {

// Internal resampler block (20 ms @ 16 kHz): small enough for wasm/shallow
// stacks, large enough to keep the per-call loop cheap.
constexpr int kStreamBlockInput = 320;
constexpr int kStreamBlockOutput = kStreamBlockInput * 3;
constexpr uint64_t kStreamInputPerFrame = 160; // 480 samples at 48 kHz / 3
constexpr uint64_t kStreamOutputPerFrame = 160;

} // namespace

struct CrispasrEnhanceStream {
    ma_resampler up;   // 16 kHz -> 48 kHz, persistent
    ma_resampler down; // 48 kHz -> 16 kHz, persistent
    DenoiseState* rnnoise = nullptr;
    float frame[kRnnoiseFrameSize] = {0.0f}; // 48 kHz accumulation
    int frame_fill = 0;                      // samples currently in `frame`
    uint64_t total_in = 0;                   // 16 kHz samples consumed
    uint64_t total_out = 0;                  // 16 kHz samples emitted
    bool up_ready = false;
    bool down_ready = false;
    bool flushed = false;
    bool failed = false;
};

namespace {

// Denoise the complete 480-sample frame in `frame` and downsample it into
// `down_out` (capacity kRnnoiseFrameSize). Resets frame_fill on success.
int32_t stream_denoise_frame(CrispasrEnhanceStream* s, float* down_out, uint64_t* down_count) {
    for (int i = 0; i < kRnnoiseFrameSize; ++i)
        s->frame[i] *= kRnnoiseScale;
    rnnoise_process_frame(s->rnnoise, s->frame, s->frame);
    for (int i = 0; i < kRnnoiseFrameSize; ++i)
        s->frame[i] /= kRnnoiseScale;

    ma_uint64 frames_in = static_cast<ma_uint64>(kRnnoiseFrameSize);
    ma_uint64 frames_out = static_cast<ma_uint64>(kRnnoiseFrameSize);
    ma_result rc = ma_resampler_process_pcm_frames(&s->down, s->frame, &frames_in, down_out, &frames_out);
    if (rc != MA_SUCCESS || frames_in != static_cast<ma_uint64>(kRnnoiseFrameSize) ||
        frames_out == 0 || frames_out > static_cast<ma_uint64>(kRnnoiseFrameSize)) {
        s->failed = true;
        return kCrispasrEnhanceStreamInternalError;
    }
    s->frame_fill = 0;
    *down_count = static_cast<uint64_t>(frames_out);
    return 0;
}

} // namespace

CrispasrEnhanceStream* crispasr_enhance_stream_create() {
    CrispasrEnhanceStream* s = new (std::nothrow) CrispasrEnhanceStream();
    if (s == nullptr)
        return nullptr;

    ma_resampler_config up_cfg = ma_resampler_config_init(ma_format_f32, /*channels=*/1, kInputSampleRate,
                                                          kRnnoiseSampleRate, ma_resample_algorithm_linear);
    if (ma_resampler_init(&up_cfg, NULL, &s->up) != MA_SUCCESS) {
        delete s;
        return nullptr;
    }
    s->up_ready = true;

    ma_resampler_config down_cfg = ma_resampler_config_init(ma_format_f32, /*channels=*/1, kRnnoiseSampleRate,
                                                            kInputSampleRate, ma_resample_algorithm_linear);
    if (ma_resampler_init(&down_cfg, NULL, &s->down) != MA_SUCCESS) {
        ma_resampler_uninit(&s->up, NULL);
        delete s;
        return nullptr;
    }
    s->down_ready = true;

    s->rnnoise = rnnoise_create(NULL);
    if (s->rnnoise == nullptr) {
        ma_resampler_uninit(&s->up, NULL);
        ma_resampler_uninit(&s->down, NULL);
        delete s;
        return nullptr;
    }
    return s;
}

void crispasr_enhance_stream_destroy(CrispasrEnhanceStream* s) {
    if (s == nullptr)
        return;
    if (s->rnnoise != nullptr)
        rnnoise_destroy(s->rnnoise);
    if (s->up_ready)
        ma_resampler_uninit(&s->up, NULL);
    if (s->down_ready)
        ma_resampler_uninit(&s->down, NULL);
    delete s;
}

int32_t crispasr_enhance_stream_process(CrispasrEnhanceStream* s, const float* in_samples, int32_t n_samples,
                                        float* out_samples, int32_t out_cap) {
    if (s == nullptr || s->rnnoise == nullptr)
        return kCrispasrEnhanceStreamInvalidArgs;
    if (s->failed)
        return kCrispasrEnhanceStreamInternalError;
    if (s->flushed)
        return kCrispasrEnhanceStreamInvalidArgs;
    if (n_samples < 0 || n_samples > kCrispasrEnhanceStreamMaxSamples || out_cap < 0)
        return kCrispasrEnhanceStreamInvalidArgs;
    if (n_samples > 0 && in_samples == nullptr)
        return kCrispasrEnhanceStreamInvalidArgs;
    if (out_cap > 0 && out_samples == nullptr)
        return kCrispasrEnhanceStreamInvalidArgs;
    if (static_cast<uint64_t>(n_samples) > std::numeric_limits<uint64_t>::max() - s->total_in)
        return kCrispasrEnhanceStreamInternalError;

    const uint64_t new_total_in = s->total_in + static_cast<uint64_t>(n_samples);
    // Each completed 160-sample input frame emits exactly 160 output samples,
    // independent of how the input is chunked across process() calls.
    const uint64_t frames_before = s->total_in / kStreamInputPerFrame;
    const uint64_t frames_after = new_total_in / kStreamInputPerFrame;
    const uint64_t available = (frames_after - frames_before) * kStreamOutputPerFrame;
    if (available > static_cast<uint64_t>(out_cap))
        return kCrispasrEnhanceStreamOutCapTooSmall;

    int32_t written = 0;
    int32_t consumed = 0;
    while (consumed < n_samples) {
        const int block = std::min<int32_t>(n_samples - consumed, kStreamBlockInput);
        float up_out[kStreamBlockOutput];
        ma_uint64 frames_in = static_cast<ma_uint64>(block);
        ma_uint64 frames_out = static_cast<ma_uint64>(kStreamBlockOutput);
        ma_result rc =
            ma_resampler_process_pcm_frames(&s->up, in_samples + consumed, &frames_in, up_out, &frames_out);
        if (rc != MA_SUCCESS || frames_in != static_cast<ma_uint64>(block) ||
            frames_out != static_cast<ma_uint64>(block) * 3) {
            s->failed = true;
            return kCrispasrEnhanceStreamInternalError;
        }
        consumed += block;

        int32_t off = 0;
        while (off < static_cast<int32_t>(frames_out)) {
            const int take = std::min(kRnnoiseFrameSize - s->frame_fill, static_cast<int>(frames_out) - off);
            std::memcpy(s->frame + s->frame_fill, up_out + off, static_cast<size_t>(take) * sizeof(float));
            s->frame_fill += take;
            off += take;
            if (s->frame_fill == kRnnoiseFrameSize) {
                float down_out[kRnnoiseFrameSize];
                uint64_t down_count = 0;
                const int32_t rc2 = stream_denoise_frame(s, down_out, &down_count);
                if (rc2 != 0)
                    return rc2;
                if (down_count != kStreamOutputPerFrame ||
                    static_cast<uint64_t>(written) + down_count > static_cast<uint64_t>(out_cap)) {
                    s->failed = true;
                    return kCrispasrEnhanceStreamInternalError;
                }
                std::memcpy(out_samples + written, down_out, static_cast<size_t>(down_count) * sizeof(float));
                written += static_cast<int32_t>(down_count);
                s->total_out += down_count;
            }
        }
    }

    s->total_in = new_total_in;
    if (static_cast<uint64_t>(written) != available) {
        s->failed = true;
        return kCrispasrEnhanceStreamInternalError;
    }
    return written;
}

int32_t crispasr_enhance_stream_flush(CrispasrEnhanceStream* s, float* out_samples, int32_t out_cap) {
    if (s == nullptr || s->rnnoise == nullptr)
        return kCrispasrEnhanceStreamInvalidArgs;
    if (s->failed)
        return kCrispasrEnhanceStreamInternalError;
    if (out_cap < 0)
        return kCrispasrEnhanceStreamInvalidArgs;
    if (out_cap > 0 && out_samples == nullptr)
        return kCrispasrEnhanceStreamInvalidArgs;
    if (s->flushed)
        return 0;

    // All completed frames are already emitted; what remains is the final
    // partial frame (0..159 samples), which flush zero-pads and denoises once.
    const uint64_t need = s->total_in - s->total_out;
    if (need > static_cast<uint64_t>(out_cap))
        return kCrispasrEnhanceStreamOutCapTooSmall;
    if (s->frame_fill != static_cast<int>(need * 3)) {
        s->failed = true;
        return kCrispasrEnhanceStreamInternalError;
    }

    if (need > 0) {
        std::memset(s->frame + s->frame_fill, 0,
                    static_cast<size_t>(kRnnoiseFrameSize - s->frame_fill) * sizeof(float));
        float down_out[kRnnoiseFrameSize];
        uint64_t down_count = 0;
        const int32_t rc = stream_denoise_frame(s, down_out, &down_count);
        if (rc != 0)
            return rc;
        if (down_count < need) {
            s->failed = true;
            return kCrispasrEnhanceStreamInternalError;
        }
        std::memcpy(out_samples, down_out, static_cast<size_t>(need) * sizeof(float));
        s->total_out += need;
    }
    s->flushed = true;
    return static_cast<int32_t>(need);
}
