/* Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE. */
/* SAI feature front ends: the same C runs on the MCU and (through a Python binding) in training. The arithmetic is
   identical (no FMA contraction, fixed summation order); sinf/cosf/logf come from each toolchain's libm, so values
   may differ in the last bit between the host and an MCU libm - far below the model's INT8 input resolution.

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

/* Log band energies of one window (vibration, current, ...): Hann window, zero pad to n_fft (power of two,
   <= SAI_FEAT_MAX_FFT), power spectrum of bins 1..n_fft/2, `bands` equal-width bands,
   out[b] = log10(energy_b / n + 1e-6). */
sai_feat_status_t sai_band_energy(const float *x, int n, int n_fft, int bands, float *work, float *out);

/* Log-band spectrogram (the AutoML spectrogram front end): frames of n_fft samples (power of two,
   <= SAI_FEAT_MAX_FFT) every n_fft/2, symmetric Hann window, magnitude |X[k]| of bins 0..n_fft/2, averaged over
   `bands` bands given by edges[0..bands] (bin indices, increasing, edges[bands] = n_fft/2 + 1; generated with the
   model), out[b * frames + f] = log(1 + mean magnitude). Frames: 1 + (n - n_fft) / (n_fft / 2). */
int sai_logband_frames(int n, int n_fft);
sai_feat_status_t sai_logband_stft(const float *x, int n, int n_fft, int bands, const int *edges, float *work,
                                   float *out);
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
                             const float *weights, const uint8_t *chans, float *work, float *out);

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
