/* Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE. */
/* SAI AutoML on-device forecasting runtime: online exponential smoothing (ets_online) and the Theta method
   (theta_online). The state is updated once per sample (O(1) time, 72 bytes + 4 bytes per season step) and a
   forecast of the next H steps can be read at any moment. Parameters are global, fitted by the AutoML engine and
   generated as a header (sai_forecast_model.h). Same recursion as sai_automl/online.py, in float32.
   No heap, no libc, no math library. */
#ifndef SAI_FORECAST_H
#define SAI_FORECAST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { SAI_FC_ETS = 0, SAI_FC_THETA = 1 } sai_fc_kind_t;
typedef enum { SAI_FC_TREND_NONE = 0, SAI_FC_TREND_ADD = 1, SAI_FC_TREND_DAMPED = 2 } sai_fc_trend_t;

typedef struct {
    int kind;          /* sai_fc_kind_t */
    int trend;         /* sai_fc_trend_t (ETS only) */
    int season;        /* season length m (1 = no season) */
    float alpha, beta, gamma, phi;
    int mul;           /* 1: multiplicative season (ETS, positive series): y = (level + trend) * season */
} sai_fc_params_t;

typedef struct {
    const sai_fc_params_t *p;
    float *s;          /* season[m], the caller's */
    uint32_t t;        /* samples seen, saturating at UINT32_MAX (never wraps back into the initialisation) */
    uint32_t ph;       /* season phase: samples seen mod m (wraps on its own, independent of t) */
    float l, b, last, decay;        /* level, trend, last sample; Theta: (1 - alpha)^updates */
    double wn, mt, my, cty, vt;     /* Theta: running slope of y on t (Welford in double: no float32 drift) */
} sai_fc_state_t;

/* 0 on success, -1 on bad parameters. season: p->season floats. */
int sai_fc_init(sai_fc_state_t *st, const sai_fc_params_t *p, float *season);
/* One new sample of the series. */
void sai_fc_update(sai_fc_state_t *st, float y);
/* out[0..H): forecasts of the next H samples (the last value until the first season has been seen). */
void sai_fc_forecast(const sai_fc_state_t *st, int H, float *out);

/* A bank of members (ets_bank): every member runs on the series; each keeps an exponentially weighted mean absolute
   one-step error (score = lam * score + (1 - lam) * |e|, the first error as is). The forecast comes from the member
   with the lowest score (combine 0, ties -> the first) or from all, weighted by 1 / score^2 (combine 1). Memory per
   series: the members' states and seasons, plus one score and one flag each. */
typedef struct {
    int n;                          /* members */
    const sai_fc_params_t *params;  /* [n] */
    sai_fc_state_t *st;             /* [n], the caller's */
    float *score;                   /* [n], the caller's */
    uint8_t *seen;                  /* [n], the caller's */
    float lam;
    int combine;                    /* 0 select, 1 weighted */
} sai_fc_bank_t;

/* seasons: the members' season buffers back to back (sum of params[i].season floats). 0 or -1. */
int sai_fc_bank_init(sai_fc_bank_t *bk, int n, const sai_fc_params_t *params, sai_fc_state_t *st, float *seasons,
                     float *score, uint8_t *seen, float lam, int combine);
void sai_fc_bank_update(sai_fc_bank_t *bk, float y);
/* out[0..H); tmp: H floats of scratch (weighted combine only, may be 0 for select). Returns the chosen member
   (select) or -1 (weighted). */
int sai_fc_bank_forecast(const sai_fc_bank_t *bk, int H, float *out, float *tmp);

/* Anomaly score of a new sample y, then the update: |y - one-step forecast of the best member| / that member's
   running mean absolute error (scale-free). Returns -1 while no member has a running error yet. Alarm when the
   score exceeds the model's threshold (SAI_FORECAST_ALARM_THRESHOLD). Same as sai_fc_bank_update otherwise. */
float sai_fc_bank_anomaly(sai_fc_bank_t *bk, float y);

/* The signed residual behind the score: (y - forecast) / running error. Returns 1 with *r set, or 0 while no member
   is ready (no residual); updates the bank like sai_fc_bank_update. */
int sai_fc_bank_residual(sai_fc_bank_t *bk, float y, float *r);

/* Change detection: two-sided CUSUM on the residual. g+ = max(0, g+ + r - k), g- = max(0, g- - r - k); returns +1
   (upward change) or -1 (downward) when one exceeds h, then both restart; 0 otherwise. k and h come with the model
   (SAI_FORECAST_CUSUM_K, SAI_FORECAST_CUSUM_H, h calibrated for a false-alarm rate on development data). */
typedef struct {
    float k, h, gp, gn;
} sai_fc_cusum_t;
void sai_fc_cusum_init(sai_fc_cusum_t *c, float k, float h);
int sai_fc_cusum_update(sai_fc_cusum_t *c, float r);

#ifdef __cplusplus
}
#endif
#endif
