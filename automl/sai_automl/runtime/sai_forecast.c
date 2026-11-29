/* Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE. */
/* See sai_forecast.h. Compile with -ffp-contract=off to match the reference test vectors bit for bit. */
#include "sai_forecast.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

int sai_fc_init(sai_fc_state_t *st, const sai_fc_params_t *p, float *season) {
    if (!st || !p || !season || p->season < 1 || p->kind < 0 || p->kind > 1 || p->trend < 0 || p->trend > 2 ||
        !(p->alpha > 0.0f && p->alpha < 1.0f))
        return -1;
    st->p = p; st->s = season;
    for (int i = 0; i < p->season; i++) season[i] = 0.0f;
    st->t = 0; st->l = 0.0f; st->b = 0.0f; st->last = 0.0f;
    st->mt = 0.0f; st->my = 0.0f; st->cty = 0.0f; st->vt = 0.0f; st->decay = 1.0f;
    return 0;
}

void sai_fc_update(sai_fc_state_t *st, float y) {
    const sai_fc_params_t *p = st->p;
    int m = p->season;
    uint32_t t = st->t;
    float a = p->alpha;
    if (p->kind == SAI_FC_THETA) {                 /* running slope of y on t */
        float tf = (float)t, n = tf + 1.0f;
        float dt = tf - st->mt;
        float mt = st->mt + dt / n;
        float my = st->my + (y - st->my) / n;
        st->cty = st->cty + dt * (y - my);
        st->vt = st->vt + dt * (tf - mt);
        st->mt = mt; st->my = my;
    }
    st->last = y;
    st->t = t + 1;
    if (m > 1 && t < (uint32_t)m) {                /* the first season initialises the state */
        st->s[t] = y;
        if (t == (uint32_t)m - 1) {
            float sum = 0.0f;
            for (int i = 0; i < m; i++) sum += st->s[i];
            float lv = sum / (float)m;
            st->l = lv;
            for (int i = 0; i < m; i++) st->s[i] = st->s[i] - lv;
        }
        return;
    }
    if (m == 1 && t == 0) { st->l = y; return; }
    int i = (int)(t % (uint32_t)m);
    float si = m > 1 ? st->s[i] : 0.0f, ln, bn = st->b;
    if (p->kind == SAI_FC_THETA) {
        ln = a * (y - si) + (1.0f - a) * st->l;
        st->decay = st->decay * (1.0f - a);
    } else {
        float ph = p->trend == SAI_FC_TREND_DAMPED ? p->phi : 1.0f;
        ln = a * (y - si) + (1.0f - a) * (st->l + ph * st->b);
        if (p->trend != SAI_FC_TREND_NONE) bn = p->beta * (ln - st->l) + (1.0f - p->beta) * ph * st->b;
    }
    if (m > 1) st->s[i] = p->gamma * (y - ln) + (1.0f - p->gamma) * si;
    st->l = ln; st->b = bn;
}

void sai_fc_forecast(const sai_fc_state_t *st, int H, float *out) {
    const sai_fc_params_t *p = st->p;
    int m = p->season;
    float a = p->alpha;
    if (st->t < (uint32_t)(m > 1 ? m : 1)) {
        for (int h = 0; h < H; h++) out[h] = st->last;
        return;
    }
    float ph = (p->kind == SAI_FC_ETS && p->trend == SAI_FC_TREND_DAMPED) ? p->phi : 1.0f;
    float b0 = st->vt > 0.0f ? st->cty / st->vt : 0.0f, cum = 0.0f, phh = 1.0f;
    for (int h = 1; h <= H; h++) {
        float sh = m > 1 ? st->s[(st->t + (uint32_t)h - 1) % (uint32_t)m] : 0.0f;
        if (p->kind == SAI_FC_THETA) {
            out[h - 1] = st->l + b0 / 2.0f * ((float)(h - 1) + 1.0f / a - st->decay / a) + sh;
        } else {
            phh = phh * ph;
            cum = cum + phh * st->b;
            out[h - 1] = st->l + cum + sh;
        }
    }
}
