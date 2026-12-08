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

/* log for x >= FLT_MIN, deterministic on every toolchain (no libm): Cephes' logf polynomial with the same
   operation order everywhere, so host training and MCU firmware give bit-identical values. */
static float sai_logf(float x) {
    union { float f; uint32_t u; } v = { x };
    int e = (int)((v.u >> 23) & 0xffu) - 126;
    v.u = (v.u & 0x807fffffu) | 0x3f000000u;          /* mantissa in [0.5, 1) */
    float m = v.f;
    if (m < 0.70710678118654752440f) { e -= 1; m = m + m - 1.0f; } else { m = m - 1.0f; }
    float z = m * m;
    float y = 7.0376836292e-2f;
    y = y * m - 1.1514610310e-1f; y = y * m + 1.1676998740e-1f; y = y * m - 1.2420140846e-1f;
    y = y * m + 1.4249322787e-1f; y = y * m - 1.6668057665e-1f; y = y * m + 2.0000714765e-1f;
    y = y * m - 2.4999993993e-1f; y = y * m + 3.3333331174e-1f;
    y = y * m * z;
    float fe = (float)e;
    y = y + -2.12194440e-4f * fe;
    y = y + -0.5f * z;
    float r = m + y;
    return r + 0.693359375f * fe;
}

/* In-place iterative radix-2 complex FFT. Twiddles from the generated tables (cos / sin of -2 pi j / n, j < n/2),
   or from sinf/cosf per stage when there are none (MFCC, band energies). No heap. */
static void fft(float *re, float *im, int n, const sai_fft_tables_t *tab) {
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
            float wr, wi;
            if (tab) { wr = tab->cos_tw[k * (n / len)]; wi = tab->sin_tw[k * (n / len)]; }
            else { wr = cosf(ang * (float)k); wi = sinf(ang * (float)k); }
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
static void power_spectrum(const float *x, int n, int n_fft, float *re, float *im, const sai_fft_tables_t *tab) {
    for (int i = 0; i < n_fft; i++) {
        float w = i >= n ? 0.0f : tab ? tab->window[i]
                  : n > 1 ? 0.5f - 0.5f * cosf(2.0f * SAI_PI * (float)i / (float)(n - 1)) : 0.0f;
        re[i] = i < n ? x[i] * w : 0.0f;
        im[i] = 0.0f;
    }
    fft(re, im, n_fft, tab);
    for (int k = 0; k <= n_fft / 2; k++) re[k] = re[k] * re[k] + im[k] * im[k];
}

sai_feat_status_t sai_band_energy(const float *x, int n, int n_fft, int bands, float *work, float *out) {
    if (!x || !work || !out || !is_pow2(n_fft) || n_fft > SAI_FEAT_MAX_FFT || n < 2 || n > n_fft || bands < 1 ||
        bands > n_fft / 2)
        return SAI_FEAT_BAD_ARG;
    float *re = work, *im = work + SAI_FEAT_MAX_FFT;
    power_spectrum(x, n, n_fft, re, im, 0);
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
    return sai_logf(1.0f + s / (float)(edges[b + 1] - edges[b]));
}

int sai_logband_frames(int n, int n_fft) {
    int hop = n_fft / 2 > 0 ? n_fft / 2 : 1;
    return (n_fft < 2 || n < n_fft) ? 0 : 1 + (n - n_fft) / hop;
}

sai_feat_status_t sai_logband_stft(const float *x, int n, int n_fft, int bands, const int *edges,
                                   const sai_fft_tables_t *tab, float *work, float *out) {
    int nb = n_fft / 2 + 1, frames = sai_logband_frames(n, n_fft), hop = n_fft / 2;
    if (!x || !edges || !work || !out || !is_pow2(n_fft) || n_fft > SAI_FEAT_MAX_FFT || frames < 1 || bands < 1 ||
        bands > nb || edges[0] != 0 || edges[bands] != nb)
        return SAI_FEAT_BAD_ARG;
    for (int b = 0; b < bands; b++)
        if (edges[b + 1] <= edges[b]) return SAI_FEAT_BAD_ARG;
    float *re = work, *im = work + n_fft;      /* 2 * n_fft floats of work, not the MFCC-sized buffer */
    for (int f = 0; f < frames; f++) {
        power_spectrum(x + f * hop, n_fft, n_fft, re, im, tab);
        for (int b = 0; b < bands; b++) out[b * frames + f] = band_value(re, edges, b);
    }
    return SAI_FEAT_OK;
}

static void put(float v, float *out, int8_t *outq, const sai_feat_q8_t *q, int i) {
    if (outq) {
        if (v != v) v = 0.0f;              /* NaN -> the zero point: a NaN survives the clamp and its int8 cast is UB */
        float r = v * q->a + q->b;
        if (r != r) r = 0.0f;              /* NaN quantiser constants: same guard */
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
                                          const int *edges, const sai_fft_tables_t *tab, const float *a,
                                          const float *b, int16_t *ring) {
    int nb = n_fft / 2 + 1, frames = sai_logband_frames(n, n_fft);
    if (!s || !edges || !a || !b || !ring || channels < 1 || !is_pow2(n_fft) || n_fft > SAI_FEAT_MAX_FFT ||
        frames < 1 || bands < 1 || bands > nb || edges[0] != 0 || edges[bands] != nb)
        return SAI_FEAT_BAD_ARG;
    for (int i = 0; i < bands; i++)
        if (edges[i + 1] <= edges[i]) return SAI_FEAT_BAD_ARG;
    s->channels = channels; s->n = n; s->n_fft = n_fft; s->bands = bands; s->frames = frames;
    s->edges = edges; s->tab = tab; s->a = a; s->b = b; s->ring = ring;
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
                power_spectrum(re, nf, nf, re, im, s->tab);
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
                                    const uint8_t *chans, const float *fa, const float *fb, float *work, float *out,
                                    int8_t *outq, const sai_feat_q8_t *q) {
    if ((!xf && (!xi || !a || !b)) || !kernels || !weights || !chans || !work || bad_out(out, outq, q) ||
        channels < 1 || n < 2 || n_kernels < 1 || (fa == 0) != (fb == 0))
        return SAI_FEAT_BAD_ARG;
    for (int k = 0; k < n_kernels; k++) {
        const sai_rocket_kernel_t *kr = &kernels[k];
        const float *w = weights + kr->w_off;
        for (int c = 0; c < kr->n_ch; c++)
            if (chans[kr->ch_off + c] >= channels) return SAI_FEAT_BAD_ARG;
        chan_sum(xf, xi, a, b, n, chans + kr->ch_off, kr->n_ch, work);
        int span = (kr->len - 1) * kr->dilation, outs = n + 2 * kr->pad - span;
        if (outs < 1) {
            put(fa ? 0.0f * fa[2 * k] + fb[2 * k] : 0.0f, out, outq, q, 2 * k);
            put(fa ? 0.0f * fa[2 * k + 1] + fb[2 * k + 1] : 0.0f, out, outq, q, 2 * k + 1);
            continue;
        }
        int pos = 0;
        float mx = -3.402823466e+38f;
        int lo = kr->pad < outs ? kr->pad : outs, hi = n - span + kr->pad;   /* branch-free interior, same order */
        if (hi > outs) hi = outs;
        if (hi < lo) hi = lo;
        for (int t = 0; t < outs; t++) {
            float s = kr->bias;
            if (t >= lo && t < hi) {
                const float *p = work + t - kr->pad;
                for (int i = 0; i < kr->len; i++) s += w[i] * p[i * kr->dilation];
            } else {
                for (int i = 0; i < kr->len; i++) {
                    int idx = t + i * kr->dilation - kr->pad;
                    if (idx >= 0 && idx < n) s += w[i] * work[idx];
                }
            }
            if (s > 0.0f) pos++;
            if (s > mx) mx = s;
        }
        float ppv = (float)pos / (float)outs;
        put(fa ? ppv * fa[2 * k] + fb[2 * k] : ppv, out, outq, q, 2 * k);
        put(fa ? mx * fa[2 * k + 1] + fb[2 * k + 1] : mx, out, outq, q, 2 * k + 1);
    }
    return SAI_FEAT_OK;
}

sai_feat_status_t sai_rocket_i16(const int16_t *x, const float *a, const float *b, int channels, int n, int n_kernels,
                                 const sai_rocket_kernel_t *kernels, const float *weights, const uint8_t *chans,
                                 const float *feat_a, const float *feat_b, float *work, float *out, int8_t *outq,
                                 const sai_feat_q8_t *q) {
    return rocket_any(0, x, a, b, channels, n, n_kernels, kernels, weights, chans, feat_a, feat_b, work, out, outq, q);
}

/* units [u0, u1) with the same dilation and channel set as units[u0] (they are stored dilation-major) */
static int same_group(const sai_minirocket_unit_t *x, const sai_minirocket_unit_t *y, const uint8_t *chans) {
    if (x->dilation != y->dilation || x->n_ch != y->n_ch) return 0;
    for (int c = 0; c < x->n_ch; c++)
        if (chans[x->ch_off + c] != chans[y->ch_off + c]) return 0;
    return 1;
}

static int check_unit(const sai_minirocket_unit_t *un, const uint8_t *chans, int channels) {
    if (un->taps[0] > 8 || un->taps[1] > 8 || un->taps[2] > 8 || un->n_ch < 1 || un->dilation < 1 ||
        (un->pad != 0 && un->pad != 4 * un->dilation))
        return 0;
    for (int c = 0; c < un->n_ch; c++)
        if (chans[un->ch_off + c] >= channels) return 0;
    return 1;
}

/* MiniRocket, float. work: 3 * n floats = channel sum xs, nine-tap sum S (in padded coordinates: S[t] = sum of
   xs[t + i * d - 4 * d], i = 0..8, zeros outside, accumulated in tap order), kernel output. A group of units with
   the same dilation and channels computes xs and S once; every kernel of the group then needs only its three taps:
   padded (pad = 4d) kernel at t: 3 * (xs[t+o0-4d] + xs[t+o1-4d] + xs[t+o2-4d]) - S[t], t < n;
   unpadded kernel at u: 3 * (xs[u+o0] + xs[u+o1] + xs[u+o2]) - S[u + 4d], u < n - 8d.
   The engine adds in the same order, so the floats are identical. */
static sai_feat_status_t minirocket_any(const float *xf, const int16_t *xi, const float *a, const float *b,
                                        int channels, int n, int n_units, const sai_minirocket_unit_t *units,
                                        const float *biases, const uint8_t *chans, const float *fa, const float *fb,
                                        float *work, float *out, int8_t *outq, const sai_feat_q8_t *q) {
    if ((fa == 0) != (fb == 0)) return SAI_FEAT_BAD_ARG;
    if ((!xf && (!xi || !a || !b)) || !units || !biases || !chans || !work || bad_out(out, outq, q) ||
        channels < 1 || n < 9 || n_units < 1)
        return SAI_FEAT_BAD_ARG;
    float *xs = work, *S = work + n, *conv = work + 2 * n;
    const sai_minirocket_unit_t *grp = 0;
    for (int u = 0; u < n_units; u++) {
        const sai_minirocket_unit_t *un = &units[u];
        if (!check_unit(un, chans, channels)) return SAI_FEAT_BAD_ARG;
        int d = un->dilation, p4 = 4 * d;
        if (!grp || !same_group(grp, un, chans)) {          /* a new group: channel sum and nine-tap sum */
            grp = un;
            chan_sum(xf, xi, a, b, n, chans + un->ch_off, un->n_ch, xs);
            int padded = 0;                     /* S over the whole window only if a padded kernel needs it */
            for (int v = u; v < n_units && same_group(grp, &units[v], chans); v++) padded |= units[v].pad != 0;
            int s_lo = padded ? 0 : p4, s_hi = padded ? n : n - p4;
            for (int t = s_lo; t < s_hi; t++) {
                float all = 0.0f;
                int t0 = t - p4;
                if (t0 >= 0 && t0 + 8 * d < n) {
                    const float *pp = xs + t0;
                    all += pp[0]; all += pp[d]; all += pp[2 * d]; all += pp[3 * d]; all += pp[4 * d];
                    all += pp[5 * d]; all += pp[6 * d]; all += pp[7 * d]; all += pp[8 * d];
                } else {
                    for (int i = 0; i < 9; i++) {
                        int idx = t0 + i * d;
                        all += (idx >= 0 && idx < n) ? xs[idx] : 0.0f;
                    }
                }
                S[t] = all;
            }
        }
        int outs = n + 2 * un->pad - 8 * d;
        const float *bs = biases + un->b_off;
        if (outs < 1) {
            for (int j = 0; j < un->n_bias; j++) {
                int k = un->b_off + j;
                put(fa ? 0.0f * fa[k] + fb[k] : 0.0f, out, outq, q, k);
            }
            continue;
        }
        int o0 = un->taps[0] * d, o1 = un->taps[1] * d, o2 = un->taps[2] * d;
        if (un->pad) {
            for (int t = 0; t < outs; t++) {
                int i0 = t + o0 - p4, i1 = t + o1 - p4, i2 = t + o2 - p4;
                float three = 0.0f;
                three += (i0 >= 0 && i0 < n) ? xs[i0] : 0.0f;
                three += (i1 >= 0 && i1 < n) ? xs[i1] : 0.0f;
                three += (i2 >= 0 && i2 < n) ? xs[i2] : 0.0f;
                conv[t] = 3.0f * three - S[t];
            }
        } else {
            for (int t = 0; t < outs; t++) {
                float three = 0.0f;
                three += xs[t + o0]; three += xs[t + o1]; three += xs[t + o2];
                conv[t] = 3.0f * three - S[t + p4];
            }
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
                             const float *weights, const uint8_t *chans, const float *feat_a, const float *feat_b,
                             float *work, float *out) {
    if (!x) return SAI_FEAT_BAD_ARG;
    return rocket_any(x, 0, 0, 0, channels, n, n_kernels, kernels, weights, chans, feat_a, feat_b, work, out, 0, 0);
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
        c->n_coef < 1 || c->n_coef > c->n_mels || c->sample_rate < 1 || !(c->f_hi > c->f_lo) ||
        c->stride < 1 || !(c->f_lo >= 0.0f) || n < c->frame)
        return SAI_FEAT_BAD_ARG;
    float *re = work, *im = work + SAI_FEAT_MAX_FFT, *mel = work + 2 * SAI_FEAT_MAX_FFT;
    int frames = sai_mfcc_frames(c, n), bins = c->n_fft / 2;
    float m_lo = hz_to_mel(c->f_lo), m_hi = hz_to_mel(c->f_hi);
    for (int f = 0; f < frames; f++) {
        power_spectrum(audio + f * c->stride, c->frame, c->n_fft, re, im, 0);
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

sai_feat_status_t sai_minirocket_q15(const int16_t *x, const int32_t *qa, const int32_t *qb, int channels, int n,
                                     int stride, int n_units, const sai_minirocket_unit_t *units, const int32_t *thresholds,
                                     const uint8_t *chans, const float *feat_a, const float *feat_b, void *work,
                                     float *out, int8_t *outq, const sai_feat_q8_t *q) {
    if (!x || !qa || !qb || !units || !thresholds || !chans || !work || bad_out(out, outq, q) || channels < 1 ||
        n < 9 || n_units < 1 || (feat_a == 0) != (feat_b == 0) || (stride != 1 && stride != 2 && stride != 4))
        return SAI_FEAT_BAD_ARG;
    int32_t *xs = (int32_t *)work, *S = xs + n, *conv = S + n;
    int16_t *norm = (int16_t *)(conv + n);
    for (int c = 0; c < channels; c++)              /* per-channel normalisation, once per window */
        for (int t = 0; t < n; t++) {
            int64_t v = ((int64_t)x[c * n + t] * qa[c] + qb[c]) >> 15;
            norm[c * n + t] = (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
        }
    const sai_minirocket_unit_t *grp = 0;
    for (int u = 0; u < n_units; u++) {
        const sai_minirocket_unit_t *un = &units[u];
        if (!check_unit(un, chans, channels)) return SAI_FEAT_BAD_ARG;
        int d = un->dilation, p4 = 4 * d;
        if (!grp || !same_group(grp, un, chans)) {          /* shared by the units of a group (see the float one) */
            grp = un;
            for (int t = 0; t < n; t++) xs[t] = 0;
            for (int c = 0; c < un->n_ch; c++) {
                const int16_t *pp = norm + chans[un->ch_off + c] * n;
                for (int t = 0; t < n; t++) xs[t] += pp[t];
            }
            int padded = 0;
            for (int v = u; v < n_units && same_group(grp, &units[v], chans); v++) padded |= units[v].pad != 0;
            int s_lo = padded ? 0 : p4, s_hi = padded ? n : n - p4;
            for (int t = s_lo; t < s_hi; t++) {
                int32_t all = 0;
                int t0 = t - p4;
                if (t0 >= 0 && t0 + 8 * d < n) {
                    const int32_t *pp = xs + t0;
                    all = pp[0] + pp[d] + pp[2 * d] + pp[3 * d] + pp[4 * d] + pp[5 * d] + pp[6 * d] + pp[7 * d] +
                          pp[8 * d];
                } else {
                    for (int i = 0; i < 9; i++) {
                        int idx = t0 + i * d;
                        all += (idx >= 0 && idx < n) ? xs[idx] : 0;
                    }
                }
                S[t] = all;
            }
        }
        int outs = n + 2 * un->pad - 8 * d;
        const int32_t *th = thresholds + un->b_off;
        if (outs < 1) {
            for (int j = 0; j < un->n_bias; j++) {
                int k = un->b_off + j;
                put(feat_a ? 0.0f * feat_a[k] + feat_b[k] : 0.0f, out, outq, q, k);
            }
            continue;
        }
        int o0 = un->taps[0] * d, o1 = un->taps[1] * d, o2 = un->taps[2] * d;
        if (un->pad) {
            for (int t = 0; t < outs; t += stride) {
                int i0 = t + o0 - p4, i1 = t + o1 - p4, i2 = t + o2 - p4;
                int32_t three = ((i0 >= 0 && i0 < n) ? xs[i0] : 0) + ((i1 >= 0 && i1 < n) ? xs[i1] : 0) +
                                ((i2 >= 0 && i2 < n) ? xs[i2] : 0);
                conv[t] = 3 * three - S[t];
            }
        } else {
            for (int t = 0; t < outs; t += stride) conv[t] = 3 * (xs[t + o0] + xs[t + o1] + xs[t + o2]) - S[t + p4];
        }
        for (int j = 0; j < un->n_bias; j++) {
            int pos = 0;
            int32_t bb = th[j];
            for (int t = 0; t < outs; t += stride) pos += conv[t] > bb;
            int k = un->b_off + j;
            float v = (float)pos / (float)((outs + stride - 1) / stride);
            put(feat_a ? v * feat_a[k] + feat_b[k] : v, out, outq, q, k);
        }
    }
    return SAI_FEAT_OK;
}

/* ---- streaming integer MiniRocket ---------------------------------------------------------------------------- */
static int32_t ring_at(const sai_minirocket_stream_t *s, int ch_off, int n_ch, int idx) {
    /* normalised channel sum at window index idx (0 outside [0, n), i.e. the zero padding) */
    if (idx < 0 || idx >= s->n) return 0;
    int32_t v = 0;
    int slot = idx % s->ring_len;
    for (int c = 0; c < n_ch; c++) v += s->ring[s->chans[ch_off + c] * s->ring_len + slot];
    return v;
}

/* the nine tap values (channel sums) of a group whose last tap is window index last; returns their sum */
static int32_t group_taps(const sai_minirocket_stream_t *s, const sai_minirocket_unit_t *g, int last, int32_t *v) {
    int d = g->dilation, first = last - 8 * d;
    int32_t all = 0;
    for (int i = 0; i < 9; i++) {
        v[i] = ring_at(s, g->ch_off, g->n_ch, first + i * d);
        all += v[i];
    }
    return all;
}

/* the same for a group whose nine taps all lie inside the window (first tap >= 0): ring slots step by d without a
   modulo or bounds checks. slot_last is the ring slot of the last tap. Same sums in the same order as group_taps. */
static int32_t group_taps_in(const sai_minirocket_stream_t *s, const sai_minirocket_unit_t *g, int slot_last,
                             int32_t *v) {
    int d = g->dilation, R = s->ring_len, i0 = slot_last - 8 * d;
    if (i0 < 0) i0 += R;
    const uint8_t *ch = s->chans + g->ch_off;
    int32_t all = 0;
    if (g->n_ch == 1) {
        const int16_t *row = s->ring + ch[0] * R;
        for (int i = 0; i < 9; i++) {
            v[i] = row[i0];
            all += v[i];
            i0 += d;
            if (i0 >= R) i0 -= R;
        }
        return all;
    }
    if (g->n_ch == 2 || g->n_ch == 3) {               /* the common multichannel cases, rows in registers */
        const int16_t *r0 = s->ring + ch[0] * R, *r1 = s->ring + ch[1] * R;
        const int16_t *r2 = g->n_ch == 3 ? s->ring + ch[2] * R : 0;
        for (int i = 0; i < 9; i++) {
            int32_t x = (int32_t)r0[i0] + r1[i0];
            if (r2) x += r2[i0];
            v[i] = x;
            all += x;
            i0 += d;
            if (i0 >= R) i0 -= R;
        }
        return all;
    }
    for (int i = 0; i < 9; i++) {
        int32_t x = 0;
        for (int c = 0; c < g->n_ch; c++) x += s->ring[ch[c] * R + i0];
        v[i] = x;
        all += x;
        i0 += d;
        if (i0 >= R) i0 -= R;
    }
    return all;
}

static void unit_count(sai_minirocket_stream_t *s, const sai_minirocket_unit_t *un, const int32_t *v, int32_t all) {
    int32_t conv = 3 * (v[un->taps[0]] + v[un->taps[1]] + v[un->taps[2]]) - all;
    const int32_t *th = s->thresholds + un->b_off;
    if (s->sorted) {                 /* r = thresholds below conv; histogram bin r (bin 0 counts for no feature) */
        int lo = 0, hi = un->n_bias;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (th[mid] < conv) lo = mid + 1; else hi = mid;
        }
        if (lo) s->counts[un->b_off + lo - 1]++;
        return;
    }
    for (int j = 0; j < un->n_bias; j++) s->counts[un->b_off + j] += conv > th[j];
}

/* sorted thresholds: the histogram (counts[r - 1] = outputs with exactly r thresholds below them) becomes, for
   feature j, the outputs above its threshold = outputs with at least u_j thresholds below them, u_j = thresholds
   <= th[j] (ties share a count) */
static void unit_counts_from_histogram(sai_minirocket_stream_t *s, const sai_minirocket_unit_t *un) {
    uint16_t *h = s->counts + un->b_off;
    const int32_t *th = s->thresholds + un->b_off;
    for (int r = un->n_bias - 2; r >= 0; r--) h[r] = (uint16_t)(h[r] + h[r + 1]);   /* suffix sums */
    for (int j = 0; j < un->n_bias; j++) {
        int u = j + 1;
        while (u < un->n_bias && th[u] == th[j]) u++;
        h[j] = h[u - 1];
    }
}

sai_feat_status_t sai_minirocket_stream_init_remap(sai_minirocket_stream_t *s, int channels, int n, int stride,
                                                   int n_units, const sai_minirocket_unit_t *units,
                                                   const int32_t *thresholds, const uint8_t *chans,
                                                   const int32_t *qa, const int32_t *qb, const float *feat_a,
                                                   const float *feat_b, int16_t *ring, int ring_len, uint16_t *counts,
                                                   const uint8_t *ring_src, int ring_channels) {
    if (!s || !units || !thresholds || !chans || !qa || !qb || !ring || !counts || channels < 1 || n < 9 ||
        n_units < 1 || (feat_a == 0) != (feat_b == 0) || n > 65535 || (stride != 1 && stride != 2 && stride != 4) ||
        ring_channels < 1 || ring_channels > channels)
        return SAI_FEAT_BAD_ARG;
    if (ring_src)
        for (int r = 0; r < ring_channels; r++)
            if (ring_src[r] >= channels) return SAI_FEAT_BAD_ARG;
    int reach = 0, nf = 0;
    for (int u = 0; u < n_units; u++) {
        if (!check_unit(&units[u], chans, ring_channels)) return SAI_FEAT_BAD_ARG;
        if (8 * units[u].dilation > reach) reach = 8 * units[u].dilation;
        if (units[u].b_off + units[u].n_bias > nf) nf = units[u].b_off + units[u].n_bias;
    }
    if (ring_len < reach + 1) return SAI_FEAT_BAD_ARG;
    s->channels = channels; s->n = n; s->stride = stride; s->n_units = n_units; s->ring_len = ring_len; s->max_reach = reach;
    s->units = units; s->thresholds = thresholds; s->chans = chans; s->qa = qa; s->qb = qb;
    s->feat_a = feat_a; s->feat_b = feat_b; s->ring = ring; s->counts = counts; s->k = 0; s->sorted = 1;
    s->ring_channels = ring_channels; s->ring_src = ring_src;
    for (int u = 0; u < n_units; u++)
        for (int j = 1; j < units[u].n_bias; j++)
            if (thresholds[units[u].b_off + j] < thresholds[units[u].b_off + j - 1]) s->sorted = 0;
    for (int i = 0; i < nf; i++) counts[i] = 0;
    return SAI_FEAT_OK;
}

sai_feat_status_t sai_minirocket_stream_init(sai_minirocket_stream_t *s, int channels, int n, int stride, int n_units,
                                             const sai_minirocket_unit_t *units, const int32_t *thresholds,
                                             const uint8_t *chans, const int32_t *qa, const int32_t *qb,
                                             const float *feat_a, const float *feat_b, int16_t *ring, int ring_len,
                                             uint16_t *counts) {
    return sai_minirocket_stream_init_remap(s, channels, n, stride, n_units, units, thresholds, chans, qa, qb, feat_a,
                                            feat_b, ring, ring_len, counts, 0, channels);
}

int sai_minirocket_stream_push(sai_minirocket_stream_t *s, const int16_t *sample, float *out, int8_t *outq,
                               const sai_feat_q8_t *q) {
    if (!s || !sample || bad_out(out, outq, q)) return -1;
    int k = s->k, slot = k % s->ring_len;
    int32_t v[9], all = 0;
    for (int r = 0; r < s->ring_channels; r++) {        /* normalise and keep the channels the units read */
        int c = s->ring_src ? s->ring_src[r] : r;
        int64_t x = ((int64_t)sample[c] * s->qa[c] + s->qb[c]) >> 15;
        s->ring[r * s->ring_len + slot] = (int16_t)(x > 32767 ? 32767 : x < -32768 ? -32768 : x);
    }
    /* each unit's kernel at the position whose last tap is sample k (unpadded: position k - 8d, padded: k - 4d);
       consecutive units of a group (same dilation and channels) share the nine tap values */
    const sai_minirocket_unit_t *g = 0;
    int mask = s->stride - 1;
    for (int u = 0; u < s->n_units; u++) {
        const sai_minirocket_unit_t *un = &s->units[u];
        int pos = k - 8 * un->dilation + un->pad;      /* the unit's output position whose last tap is sample k */
        if (pos < 0 || (pos & mask)) continue;          /* stride: only every stride-th position counts */
        if (!g || !same_group(g, un, s->chans)) {
            g = un;
            all = k >= 8 * g->dilation ? group_taps_in(s, g, slot, v) : group_taps(s, g, k, v);
        }
        unit_count(s, un, v, all);
    }
    if (++s->k < s->n) return 0;
    /* window complete: the padded units' last 4d positions read zeros past the end */
    int u = 0;
    while (u < s->n_units) {
        int u1 = u + 1;
        while (u1 < s->n_units && same_group(&s->units[u], &s->units[u1], s->chans)) u1++;
        int d = s->units[u].dilation, any_pad = 0;
        for (int w = u; w < u1; w++) any_pad |= s->units[w].pad != 0;
        for (int last = s->n; any_pad && last < s->n + 4 * d; last++) {
            int pos = last - 4 * d;
            if (pos < 0 || (pos & mask)) continue;
            all = group_taps(s, &s->units[u], last, v);
            for (int w = u; w < u1; w++)
                if (s->units[w].pad) unit_count(s, &s->units[w], v, all);
        }
        u = u1;
    }
    for (int u = 0; u < s->n_units; u++) {
        const sai_minirocket_unit_t *un = &s->units[u];
        int outs = s->n + 2 * un->pad - 8 * un->dilation;
        outs = outs > 0 ? (outs + s->stride - 1) / s->stride : 0;
        if (s->sorted) unit_counts_from_histogram(s, un);
        for (int j = 0; j < un->n_bias; j++) {
            int kk = un->b_off + j;
            float v = outs > 0 ? (float)s->counts[kk] / (float)outs : 0.0f;
            put(s->feat_a ? v * s->feat_a[kk] + s->feat_b[kk] : v, out, outq, q, kk);
            s->counts[kk] = 0;
        }
    }
    s->k = 0;
    return 1;
}
