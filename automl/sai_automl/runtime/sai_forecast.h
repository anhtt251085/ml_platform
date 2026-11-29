/* Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE. */
/* SAI AutoML on-device forecasting runtime: online exponential smoothing (ets_online) and the Theta method
   (theta_online). The state is updated once per sample (O(1) time, 48 bytes + 4 bytes per season step) and a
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
} sai_fc_params_t;

typedef struct {
    const sai_fc_params_t *p;
    float *s;          /* season[m], the caller's */
    uint32_t t;        /* samples seen */
    float l, b, last;
    float mt, my, cty, vt, decay;   /* Theta: running slope (Welford) and (1 - alpha)^updates */
} sai_fc_state_t;

/* 0 on success, -1 on bad parameters. season: p->season floats. */
int sai_fc_init(sai_fc_state_t *st, const sai_fc_params_t *p, float *season);
/* One new sample of the series. */
void sai_fc_update(sai_fc_state_t *st, float y);
/* out[0..H): forecasts of the next H samples (the last value until the first season has been seen). */
void sai_fc_forecast(const sai_fc_state_t *st, int H, float *out);

#ifdef __cplusplus
}
#endif
#endif
