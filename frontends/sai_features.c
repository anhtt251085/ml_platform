/* Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE. */
/* SAI feature front ends; see sai_features.h. Float, single precision, deterministic order of operations. */
#include "sai_features.h"

#include <math.h>

/* No fused multiply-add: the FFT and filterbank must round like the training build (which uses -ffp-contract=off).
   GCC ignores `#pragma STDC FP_CONTRACT`, so use its own pragma. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

#define SAI_PI 3.14159265358979323846f

static int is_pow2(int n) { return n > 0 && (n & (n - 1)) == 0; }

/* In-place iterative radix-2 complex FFT. Twiddles from sinf/cosf per stage (no tables, no heap). */
static void fft(float *re, float *im, int n) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        float ang = -2.0f * SAI_PI / (float)len;
        for (int k = 0; k < len / 2; k++) {
            float wr = cosf(ang * (float)k), wi = sinf(ang * (float)k);
            for (int i = 0; i < n; i += len) {
                int a = i + k, b = i + k + len / 2;
                float xr = re[b] * wr - im[b] * wi;
                float xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr; im[a] += xi;
            }
        }
    }
}

/* Hann-windowed power spectrum of x[0..n) zero padded to n_fft; leaves |X[k]|^2 in re[0..n_fft/2].
   x may be re itself (the frame already in the FFT buffer): each sample is read before it is overwritten. */
static void power_spectrum(const float *x, int n, int n_fft, float *re, float *im) {
    for (int i = 0; i < n_fft; i++) {
        float w = (i < n && n > 1) ? 0.5f - 0.5f * cosf(2.0f * SAI_PI * (float)i / (float)(n - 1)) : 0.0f;
        re[i] = i < n ? x[i] * w : 0.0f;
        im[i] = 0.0f;
    }
    fft(re, im, n_fft);
    for (int k = 0; k <= n_fft / 2; k++) re[k] = re[k] * re[k] + im[k] * im[k];
}

sai_feat_status_t sai_band_energy(const float *x, int n, int n_fft, int bands, float *work, float *out) {
    if (!x || !work || !out || !is_pow2(n_fft) || n_fft > SAI_FEAT_MAX_FFT || n < 2 || n > n_fft || bands < 1 ||
        bands > n_fft / 2)
        return SAI_FEAT_BAD_ARG;
    float *re = work, *im = work + SAI_FEAT_MAX_FFT;
    power_spectrum(x, n, n_fft, re, im);
    int bins = n_fft / 2;                    /* bins 1..bins (DC dropped) */
    for (int b = 0; b < bands; b++) {
        int lo = 1 + (b * bins) / bands, hi = 1 + ((b + 1) * bins) / bands;
        float e = 0.0f;
        for (int k = lo; k < hi; k++) e += re[k];
        out[b] = log10f(e / (float)n + 1e-6f);
    }
    return SAI_FEAT_OK;
}

/* band b of a power spectrum in re[]: log(1 + mean magnitude over the band's bins) */
static float band_value(const float *re, const int *edges, int b) {
    float s = 0.0f;
    for (int k = edges[b]; k < edges[b + 1]; k++) s += sqrtf(re[k]);
    return logf(1.0f + s / (float)(edges[b + 1] - edges[b]));
}

int sai_logband_frames(int n, int n_fft) {
    int hop = n_fft / 2 > 0 ? n_fft / 2 : 1;
    return (n_fft < 2 || n < n_fft) ? 0 : 1 + (n - n_fft) / hop;
}

sai_feat_status_t sai_logband_stft(const float *x, int n, int n_fft, int bands, const int *edges, float *work,
                                   float *out) {
    int nb = n_fft / 2 + 1, frames = sai_logband_frames(n, n_fft), hop = n_fft / 2;
    if (!x || !edges || !work || !out || !is_pow2(n_fft) || n_fft > SAI_FEAT_MAX_FFT || frames < 1 || bands < 1 ||
        bands > nb || edges[0] != 0 || edges[bands] != nb)
        return SAI_FEAT_BAD_ARG;
    for (int b = 0; b < bands; b++)
        if (edges[b + 1] <= edges[b]) return SAI_FEAT_BAD_ARG;
    float *re = work, *im = work + n_fft;      /* 2 * n_fft floats of work, not the MFCC-sized buffer */
    for (int f = 0; f < frames; f++) {
        power_spectrum(x + f * hop, n_fft, n_fft, re, im);
        for (int b = 0; b < bands; b++) out[b * frames + f] = band_value(re, edges, b);
    }
    return SAI_FEAT_OK;
}

static void put(float v, float *out, int8_t *outq, const sai_feat_q8_t *q, int i) {
    if (outq) {
        float r = v * q->a + q->b;
        r = r < -128.f ? -128.f : r > 127.f ? 127.f : r;
        outq[i] = (int8_t)(r >= 0 ? r + 0.5f : r - 0.5f);
    } else {
        out[i] = v;
    }
}

static int bad_out(const float *out, const int8_t *outq, const sai_feat_q8_t *q) {
    return (out == 0) == (outq == 0) || (outq && !q);
}

sai_feat_status_t sai_logband_stream_init(sai_logband_stream_t *s, int channels, int n, int n_fft, int bands,
                                          const int *edges, const float *a, const float *b, int16_t *ring) {
    int nb = n_fft / 2 + 1, frames = sai_logband_frames(n, n_fft);
    if (!s || !edges || !a || !b || !ring || channels < 1 || !is_pow2(n_fft) || n_fft > SAI_FEAT_MAX_FFT ||
        frames < 1 || bands < 1 || bands > nb || edges[0] != 0 || edges[bands] != nb)
        return SAI_FEAT_BAD_ARG;
    for (int i = 0; i < bands; i++)
        if (edges[i + 1] <= edges[i]) return SAI_FEAT_BAD_ARG;
    s->channels = channels; s->n = n; s->n_fft = n_fft; s->bands = bands; s->frames = frames;
    s->edges = edges; s->a = a; s->b = b; s->ring = ring;
    s->t = 0; s->fill = 0; s->frame = 0;
    return SAI_FEAT_OK;
}

int sai_logband_stream_push(sai_logband_stream_t *s, const int16_t *sample, float *work, float *out, int8_t *outq,
                            const sai_feat_q8_t *q) {
    if (!s || !sample || !work || bad_out(out, outq, q)) return -1;
    int nf = s->n_fft, hop = nf / 2, C = s->channels, B = s->bands, F = s->frames;
    if (s->frame < F) {
        for (int c = 0; c < C; c++) s->ring[c * nf + s->fill] = sample[c];
        s->fill++;
        if (s->fill == nf) {                    /* a frame: every channel, then keep the second half */
            float *re = work, *im = work + nf;
            for (int c = 0; c < C; c++) {
                const int16_t *r = s->ring + c * nf;
                for (int i = 0; i < nf; i++) re[i] = (float)r[i] * s->a[c] + s->b[c];
                power_spectrum(re, nf, nf, re, im);
                for (int b = 0; b < B; b++)
                    put(band_value(re, s->edges, b), out, outq, q ? &q[c] : 0, (c * B + b) * F + s->frame);
                for (int i = 0; i < nf - hop; i++) s->ring[c * nf + i] = s->ring[c * nf + hop + i];
            }
            s->fill = nf - hop;
            s->frame++;
        }
    }
    if (++s->t < s->n) return 0;
    s->t = 0; s->fill = 0; s->frame = 0;        /* window complete; the next sample starts a new one */
    return 1;
}

/* work[t] = sum of the listed channels, as the float the model was trained on (float input, or int16 * a + b) */
static void chan_sum(const float *xf, const int16_t *xi, const float *a, const float *b, int n, const uint8_t *ch,
                     int n_ch, float *work) {
    for (int t = 0; t < n; t++) work[t] = 0.0f;
    for (int c = 0; c < n_ch; c++) {
        int k = ch[c];
        if (xf)
            for (int t = 0; t < n; t++) work[t] += xf[k * n + t];
        else
            for (int t = 0; t < n; t++) work[t] += (float)xi[k * n + t] * a[k] + b[k];
    }
}

static sai_feat_status_t rocket_any(const float *xf, const int16_t *xi, const float *a, const float *b, int channels,
                                    int n, int n_kernels, const sai_rocket_kernel_t *kernels, const float *weights,
                                    const uint8_t *chans, float *work, float *out, int8_t *outq,
                                    const sai_feat_q8_t *q) {
    if ((!xf && (!xi || !a || !b)) || !kernels || !weights || !chans || !work || bad_out(out, outq, q) ||
        channels < 1 || n < 2 || n_kernels < 1)
        return SAI_FEAT_BAD_ARG;
    for (int k = 0; k < n_kernels; k++) {
        const sai_rocket_kernel_t *kr = &kernels[k];
        const float *w = weights + kr->w_off;
        for (int c = 0; c < kr->n_ch; c++)
            if (chans[kr->ch_off + c] >= channels) return SAI_FEAT_BAD_ARG;
        chan_sum(xf, xi, a, b, n, chans + kr->ch_off, kr->n_ch, work);
        int span = (kr->len - 1) * kr->dilation, outs = n + 2 * kr->pad - span;
        if (outs < 1) { put(0.0f, out, outq, q, 2 * k); put(0.0f, out, outq, q, 2 * k + 1); continue; }
        int pos = 0;
        float mx = -3.402823466e+38f;
        for (int t = 0; t < outs; t++) {
            float s = kr->bias;
            for (int i = 0; i < kr->len; i++) {
                int idx = t + i * kr->dilation - kr->pad;
                if (idx >= 0 && idx < n) s += w[i] * work[idx];
            }
            if (s > 0.0f) pos++;
            if (s > mx) mx = s;
        }
        put((float)pos / (float)outs, out, outq, q, 2 * k);
        put(mx, out, outq, q, 2 * k + 1);
    }
    return SAI_FEAT_OK;
}

sai_feat_status_t sai_rocket_i16(const int16_t *x, const float *a, const float *b, int channels, int n, int n_kernels,
                                 const sai_rocket_kernel_t *kernels, const float *weights, const uint8_t *chans,
                                 float *work, float *out, int8_t *outq, const sai_feat_q8_t *q) {
    return rocket_any(0, x, a, b, channels, n, n_kernels, kernels, weights, chans, work, out, outq, q);
}

static sai_feat_status_t minirocket_any(const float *xf, const int16_t *xi, const float *a, const float *b,
                                        int channels, int n, int n_units, const sai_minirocket_unit_t *units,
                                        const float *biases, const uint8_t *chans, const float *fa, const float *fb,
                                        float *work, float *out, int8_t *outq, const sai_feat_q8_t *q) {
    if ((fa == 0) != (fb == 0)) return SAI_FEAT_BAD_ARG;
    if ((!xf && (!xi || !a || !b)) || !units || !biases || !chans || !work || bad_out(out, outq, q) ||
        channels < 1 || n < 9 || n_units < 1)
        return SAI_FEAT_BAD_ARG;
    for (int u = 0; u < n_units; u++) {
        const sai_minirocket_unit_t *un = &units[u];
        if (un->taps[0] > 8 || un->taps[1] > 8 || un->taps[2] > 8 || un->n_ch < 1 || un->pad > 4 * un->dilation)
            return SAI_FEAT_BAD_ARG;
        for (int c = 0; c < un->n_ch; c++)
            if (chans[un->ch_off + c] >= channels) return SAI_FEAT_BAD_ARG;
        chan_sum(xf, xi, a, b, n, chans + un->ch_off, un->n_ch, work);
        int d = un->dilation, outs = n + 2 * un->pad - 8 * d;
        const float *bs = biases + un->b_off;
        if (outs < 1) {
            for (int j = 0; j < un->n_bias; j++) {
                int k = un->b_off + j;
                put(fa ? 0.0f * fa[k] + fb[k] : 0.0f, out, outq, q, k);
            }
            continue;
        }
        float *conv = work + n;                 /* outs <= n (pad is 0 or 4 * dilation) */
        for (int t = 0; t < outs; t++) {
            float all = 0.0f, three = 0.0f;
            for (int i = 0; i < 9; i++) {
                int idx = t + i * d - un->pad;
                float v = (idx >= 0 && idx < n) ? work[idx] : 0.0f;
                all += v;
                if (i == un->taps[0] || i == un->taps[1] || i == un->taps[2]) three += v;
            }
            conv[t] = 3.0f * three - all;
        }
        for (int j = 0; j < un->n_bias; j++) {
            int pos = 0;
            for (int t = 0; t < outs; t++) pos += conv[t] > bs[j];
            int k = un->b_off + j;
            float v = (float)pos / (float)outs;
            put(fa ? v * fa[k] + fb[k] : v, out, outq, q, k);
        }
    }
    return SAI_FEAT_OK;
}

sai_feat_status_t sai_minirocket(const float *x, int channels, int n, int n_units, const sai_minirocket_unit_t *units,
                                 const float *biases, const uint8_t *chans, const float *feat_a, const float *feat_b,
                                 float *work, float *out) {
    if (!x) return SAI_FEAT_BAD_ARG;
    return minirocket_any(x, 0, 0, 0, channels, n, n_units, units, biases, chans, feat_a, feat_b, work, out, 0, 0);
}

sai_feat_status_t sai_minirocket_i16(const int16_t *x, const float *a, const float *b, int channels, int n,
                                     int n_units, const sai_minirocket_unit_t *units, const float *biases,
                                     const uint8_t *chans, const float *feat_a, const float *feat_b, float *work,
                                     float *out, int8_t *outq, const sai_feat_q8_t *q) {
    return minirocket_any(0, x, a, b, channels, n, n_units, units, biases, chans, feat_a, feat_b, work, out, outq, q);
}

sai_feat_status_t sai_rocket(const float *x, int channels, int n, int n_kernels, const sai_rocket_kernel_t *kernels,
                             const float *weights, const uint8_t *chans, float *work, float *out) {
    if (!x) return SAI_FEAT_BAD_ARG;
    return rocket_any(x, 0, 0, 0, channels, n, n_kernels, kernels, weights, chans, work, out, 0, 0);
}

static float hz_to_mel(float f) { return 2595.0f * log10f(1.0f + f / 700.0f); }
static float mel_to_hz(float m) { return 700.0f * (powf(10.0f, m / 2595.0f) - 1.0f); }

int sai_mfcc_frames(const sai_mfcc_cfg_t *c, int n) {
    if (!c || c->stride < 1 || n < c->frame) return 0;
    return 1 + (n - c->frame) / c->stride;
}

sai_feat_status_t sai_mfcc(const float *audio, int n, const sai_mfcc_cfg_t *c, float *work, float *out) {
    if (!audio || !c || !work || !out || !is_pow2(c->n_fft) || c->n_fft > SAI_FEAT_MAX_FFT ||
        c->frame > c->n_fft || c->frame < 2 || c->n_mels < 1 || c->n_mels > SAI_FEAT_MAX_MELS ||
        c->n_coef < 1 || c->n_coef > c->n_mels || c->sample_rate < 1 || !(c->f_hi > c->f_lo))
        return SAI_FEAT_BAD_ARG;
    float *re = work, *im = work + SAI_FEAT_MAX_FFT, *mel = work + 2 * SAI_FEAT_MAX_FFT;
    int frames = sai_mfcc_frames(c, n), bins = c->n_fft / 2;
    float m_lo = hz_to_mel(c->f_lo), m_hi = hz_to_mel(c->f_hi);
    for (int f = 0; f < frames; f++) {
        power_spectrum(audio + f * c->stride, c->frame, c->n_fft, re, im);
        for (int m = 0; m < c->n_mels; m++) {
            /* triangle m spans mel points m, m+1, m+2 of n_mels+2 equally spaced points */
            float f0 = mel_to_hz(m_lo + (m_hi - m_lo) * (float)m / (float)(c->n_mels + 1));
            float f1 = mel_to_hz(m_lo + (m_hi - m_lo) * (float)(m + 1) / (float)(c->n_mels + 1));
            float f2 = mel_to_hz(m_lo + (m_hi - m_lo) * (float)(m + 2) / (float)(c->n_mels + 1));
            float e = 0.0f;
            for (int k = 0; k <= bins; k++) {
                float hz = (float)k * (float)c->sample_rate / (float)c->n_fft, w = 0.0f;
                if (hz > f0 && hz <= f1) w = (hz - f0) / (f1 - f0);
                else if (hz > f1 && hz < f2) w = (f2 - hz) / (f2 - f1);
                e += w * re[k];
            }
            mel[m] = logf(e + 1e-6f);
        }
        for (int k = 0; k < c->n_coef; k++) {
            float s = 0.0f;
            for (int m = 0; m < c->n_mels; m++) s += mel[m] * cosf(SAI_PI * (float)k * ((float)m + 0.5f) / (float)c->n_mels);
            out[f * c->n_coef + k] = s * sqrtf((k == 0 ? 1.0f : 2.0f) / (float)c->n_mels);
        }
    }
    return SAI_FEAT_OK;
}
