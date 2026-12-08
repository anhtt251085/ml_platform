/* Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE. */
/* SAI feature front ends: the same C runs on the MCU and (through a Python binding) in training. The arithmetic is
   identical (no FMA contraction, fixed summation order). The AutoML front ends (log-band spectrogram, ROCKET,
   MiniRocket) use no libm function except sqrtf (correctly rounded everywhere): FFT tables come with the model and
   the log is computed here, so host and MCU are bit-identical. MFCC and band energies still call sinf / cosf /
   logf / log10f from each toolchain's libm: values may differ in the last bit, far below INT8 resolution.

   No heap, no libc beyond <math.h> (sinf, cosf, logf, sqrtf). Work memory is the caller's (SAI_FEAT_WORK_FLOATS). */
#ifndef SAI_FEATURES_H
#define SAI_FEATURES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SAI_FEAT_MAX_FFT 1024
#define SAI_FEAT_MAX_MELS 64
/* floats of work memory every call needs: re + im FFT buffers and the mel energies */
#define SAI_FEAT_WORK_FLOATS (2 * SAI_FEAT_MAX_FFT + SAI_FEAT_MAX_MELS)

typedef enum { SAI_FEAT_OK = 0, SAI_FEAT_BAD_ARG = 1 } sai_feat_status_t;

/* FFT tables generated with the model (no trigonometry at run time, identical on every toolchain):
   window[i] = Hann window of the frame (n_fft samples), cos_tw[j] / sin_tw[j] = cos / sin of -2 pi j / n_fft,
   j < n_fft / 2. NULL: computed with sinf / cosf. */
typedef struct {
    const float *window;
    const float *cos_tw;
    const float *sin_tw;
} sai_fft_tables_t;

/* Log band energies of one window (vibration, current, ...): Hann window, zero pad to n_fft (power of two,
   <= SAI_FEAT_MAX_FFT), power spectrum of bins 1..n_fft/2, `bands` equal-width bands,
   out[b] = log10(energy_b / n + 1e-6). */
sai_feat_status_t sai_band_energy(const float *x, int n, int n_fft, int bands, float *work, float *out);

/* Log-band spectrogram (the AutoML spectrogram front end): frames of n_fft samples (power of two,
   <= SAI_FEAT_MAX_FFT) every n_fft/2, symmetric Hann window, magnitude |X[k]| of bins 0..n_fft/2, averaged over
   `bands` bands given by edges[0..bands] (bin indices, increasing, edges[bands] = n_fft/2 + 1; generated with the
   model), out[b * frames + f] = log(1 + mean magnitude). Frames: 1 + (n - n_fft) / (n_fft / 2). */
int sai_logband_frames(int n, int n_fft);
sai_feat_status_t sai_logband_stft(const float *x, int n, int n_fft, int bands, const int *edges,
                                   const sai_fft_tables_t *tab, float *work, float *out);
/* work for sai_logband_stft: 2 * n_fft floats (re + im of one frame) */
#define SAI_LOGBAND_WORK_FLOATS(n_fft) (2 * (n_fft))

/* ROCKET features (Dempster et al., 2020): for each random kernel, the dilated convolution of the sum of its
   channels (zero padding `pad`), plus bias; out[2k] = proportion of positive values, out[2k+1] = maximum.
   x is channel-major [channels][n]; weights / channel lists are flat tables generated with the model.
   work: n floats (the channel sum). */
typedef struct {
    uint8_t len;        /* kernel length (7, 9 or 11) */
    uint8_t n_ch;       /* channels summed */
    uint16_t dilation;
    uint16_t pad;
    uint16_t w_off;     /* offset into the weight table */
    uint16_t ch_off;    /* offset into the channel table */
    float bias;
} sai_rocket_kernel_t;

sai_feat_status_t sai_rocket(const float *x, int channels, int n, int n_kernels, const sai_rocket_kernel_t *kernels,
                             const float *weights, const uint8_t *chans, const float *feat_a, const float *feat_b,
                             float *work, float *out);
/* feat_a / feat_b (ROCKET and MiniRocket): optional per-feature standardisation, value * feat_a[k] + feat_b[k]
   (the scaler the head was trained with); NULL for raw features. */

/* ---- int16 inputs, int8 outputs (round 9) ----------------------------------------------------------------------
   Sensors deliver int16 samples; a per-channel affine turns them into the float the model was trained on:
   value = (float)x * a[c] + b[c] (ADC scale and the training normalisation folded together). Features can be
   written straight into the model's int8 input: q = clamp(round_half_away(v * q8.a + q8.b), -128, 127), the
   formula of sai_app_quantize_f, so no float feature buffer is needed. */
typedef struct {
    float a, b;
} sai_feat_q8_t;

/* ROCKET on an int16 window [channels][n]; out (float) or outq (int8 via q) - one of them, the other NULL. */
sai_feat_status_t sai_rocket_i16(const int16_t *x, const float *a, const float *b, int channels, int n, int n_kernels,
                                 const sai_rocket_kernel_t *kernels, const float *weights, const uint8_t *chans,
                                 const float *feat_a, const float *feat_b, float *work, float *out, int8_t *outq,
                                 const sai_feat_q8_t *q);

/* Streaming log-band spectrogram: push one int16 sample per channel as it arrives; a frame is computed every
   n_fft / 2 samples, so only n_fft samples per channel are held (ring: channels * n_fft int16, the caller's),
   never the whole window. Bit-identical to sai_logband_stft on the same float values. The features of a window
   (layout [channel][band][frame]) are complete when push returns 1; the next push starts a new window. */
typedef struct {
    int channels, n, n_fft, bands, frames;
    const int *edges;
    const sai_fft_tables_t *tab;
    const float *a, *b;
    int16_t *ring;
    int t, fill, frame;
} sai_logband_stream_t;

sai_feat_status_t sai_logband_stream_init(sai_logband_stream_t *s, int channels, int n, int n_fft, int bands,
                                          const int *edges, const sai_fft_tables_t *tab, const float *a,
                                          const float *b, int16_t *ring);
/* 1: window complete, 0: more samples needed, -1: bad arguments. work: 2 * n_fft floats. With outq, q holds
   one quantizer per channel (q[c]). */
int sai_logband_stream_push(sai_logband_stream_t *s, const int16_t *sample, float *work, float *out, int8_t *outq,
                            const sai_feat_q8_t *q);

/* MiniRocket features (Dempster, Schmidt and Webb, 2021): 84 fixed kernels of length 9 (weight 2 at three taps,
   -1 at the other six) at several dilations, on the sum of a few channels; each (kernel, dilation) unit has
   n_bias biases fitted on training data and gives the proportion of positive values (PPV) per bias.
   out[b_off + j] = PPV of bias j of the unit, standardised when feat_a / feat_b are given (value * feat_a[k] +
   feat_b[k] per feature k: the scaler the head was trained with; NULL for raw PPVs). PPVs of a few useful
   kernels move by a fraction of a percent, so standardising before the int8 model input keeps them.
   Units with the same dilation and channels share their channel sum and nine-tap sum (stored consecutively).
   work: 3 * n floats. Tables are generated with the model. */
typedef struct {
    uint16_t dilation;
    uint16_t pad;
    uint8_t taps[3];    /* taps (0..8) with weight 2 */
    uint8_t n_ch;       /* channels summed */
    uint16_t ch_off;    /* offset into the channel table */
    uint16_t b_off;     /* offset into the bias table = offset of the unit's features */
    uint16_t n_bias;
} sai_minirocket_unit_t;

sai_feat_status_t sai_minirocket(const float *x, int channels, int n, int n_units, const sai_minirocket_unit_t *units,
                                 const float *biases, const uint8_t *chans, const float *feat_a, const float *feat_b,
                                 float *work, float *out);
sai_feat_status_t sai_minirocket_i16(const int16_t *x, const float *a, const float *b, int channels, int n,
                                     int n_units, const sai_minirocket_unit_t *units, const float *biases,
                                     const uint8_t *chans, const float *feat_a, const float *feat_b, float *work,
                                     float *out, int8_t *outq, const sai_feat_q8_t *q);

/* Integer MiniRocket (no floating point until the per-feature scaling of the output): each int16 sample is
   normalised per channel in Q15, v = (x * qa[c] + qb[c]) >> 15 (saturated to int16), the unit's channels are summed
   in int32, the kernel is 3 * (three taps) - (all nine) in int32, and each feature counts the positions above its
   integer threshold. The engine fits the thresholds on the same integers, so host and MCU agree exactly.
   stride (1, 2 or 4): each feature counts every stride-th kernel output position only (0, stride, 2 * stride, ...),
   the proportion over ceil(outs / stride) positions: about stride times less work.
   work: SAI_MINIROCKET_Q15_WORK_BYTES(channels, n) bytes, 4-byte aligned. */
#define SAI_MINIROCKET_Q15_WORK_BYTES(channels, n) (12 * (n) + 2 * (channels) * (n))
sai_feat_status_t sai_minirocket_q15(const int16_t *x, const int32_t *qa, const int32_t *qb, int channels, int n,
                                     int stride, int n_units, const sai_minirocket_unit_t *units, const int32_t *thresholds,
                                     const uint8_t *chans, const float *feat_a, const float *feat_b, void *work,
                                     float *out, int8_t *outq, const sai_feat_q8_t *q);

/* Streaming integer MiniRocket: push one int16 sample per channel as it arrives. Only the last
   ring_len >= 8 * (largest dilation) + 1 normalised samples per channel are kept (ring: channels * ring_len int16)
   and one uint16 count per feature (counts); each unit evaluates its kernel at the position whose last tap just
   arrived. The features of a window are identical to sai_minirocket_q15's (integer sums: exact). push returns 1
   when the window is complete (features in out / outq), 0 while it fills, -1 on bad arguments.
   When every unit's thresholds are sorted (the engine emits them so), each kernel output costs one binary search
   and one increment of a per-unit histogram (kept in counts) instead of a compare per feature; else per feature. */
typedef struct {
    int channels, n, n_units, ring_len, max_reach, stride;
    const sai_minirocket_unit_t *units;
    const int32_t *thresholds, *qa, *qb;
    const uint8_t *chans;
    const float *feat_a, *feat_b;
    int16_t *ring;
    uint16_t *counts;
    int k;
    int sorted;         /* 1: thresholds sorted within every unit, counts hold histograms (set by init) */
    int ring_channels;  /* rows of the ring: the channels the units read (= channels without a remap) */
    const uint8_t *ring_src;    /* ring row r holds input channel ring_src[r] (NULL: row r = channel r) */
} sai_minirocket_stream_t;

sai_feat_status_t sai_minirocket_stream_init(sai_minirocket_stream_t *s, int channels, int n, int stride, int n_units,
                                             const sai_minirocket_unit_t *units, const int32_t *thresholds,
                                             const uint8_t *chans, const int32_t *qa, const int32_t *qb,
                                             const float *feat_a, const float *feat_b, int16_t *ring, int ring_len,
                                             uint16_t *counts);
/* Channel remap (many-channel data): the ring keeps only the ring_channels input channels the units read, row r
   = input channel ring_src[r] (ring: ring_channels * ring_len int16); chans then holds ring rows (< ring_channels),
   not input channels. qa / qb stay indexed by input channel and sample[] still carries every input channel.
   sai_minirocket_stream_init is this with ring_src = NULL and ring_channels = channels. */
sai_feat_status_t sai_minirocket_stream_init_remap(sai_minirocket_stream_t *s, int channels, int n, int stride,
                                                   int n_units, const sai_minirocket_unit_t *units,
                                                   const int32_t *thresholds, const uint8_t *chans,
                                                   const int32_t *qa, const int32_t *qb, const float *feat_a,
                                                   const float *feat_b, int16_t *ring, int ring_len, uint16_t *counts,
                                                   const uint8_t *ring_src, int ring_channels);
int sai_minirocket_stream_push(sai_minirocket_stream_t *s, const int16_t *sample, float *out, int8_t *outq,
                               const sai_feat_q8_t *q);

typedef struct {
    int sample_rate;   /* Hz */
    int frame;         /* samples per frame (<= n_fft) */
    int stride;        /* samples between frames */
    int n_fft;         /* power of two <= SAI_FEAT_MAX_FFT */
    int n_mels;        /* <= SAI_FEAT_MAX_MELS */
    int n_coef;        /* MFCC coefficients kept (<= n_mels) */
    float f_lo, f_hi;  /* mel filterbank edges, Hz */
} sai_mfcc_cfg_t;

/* Number of frames for n input samples: 1 + (n - frame) / stride (0 when n < frame). */
int sai_mfcc_frames(const sai_mfcc_cfg_t *cfg, int n);

/* MFCC of a signal: per frame Hann window, power spectrum, triangular mel filterbank, log, orthonormal DCT-II.
   out is frames x n_coef, row major. Audio is float in [-1, 1]. */
sai_feat_status_t sai_mfcc(const float *audio, int n, const sai_mfcc_cfg_t *cfg, float *work, float *out);

#ifdef __cplusplus
}
#endif
#endif
