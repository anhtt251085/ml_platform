/* Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE. */
/* See sai_forecast.h. Compile with -ffp-contract=off to match the reference test vectors bit for bit. */
#include "sai_forecast.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

/* divisor guard of the multiplicative season: |v| >= 1e-6, sign kept (the engine uses the same) */
static float safe_div(float v) { return v >= 1e-6f || v <= -1e-6f ? v : (v < 0.0f ? -1e-6f : 1e-6f); }
static int is_mul(const sai_fc_params_t *p) { return p->mul && p->season > 1 && p->kind == SAI_FC_ETS; }

int sai_fc_init(sai_fc_state_t *st, const sai_fc_params_t *p, float *season) {
    if (!st || !p || !season || p->season < 1 || p->kind < 0 || p->kind > 1 || p->trend < 0 || p->trend > 2 ||
        !(p->alpha > 0.0f && p->alpha < 1.0f))
        return -1;
    st->p = p; st->s = season;
    for (int i = 0; i < p->season; i++) season[i] = 0.0f;
    st->t = 0; st->ph = 0; st->l = 0.0f; st->b = 0.0f; st->last = 0.0f; st->decay = 1.0f;
    st->wn = 0.0; st->mt = 0.0; st->my = 0.0; st->cty = 0.0; st->vt = 0.0;
    return 0;
}

void sai_fc_update(sai_fc_state_t *st, float y) {
    const sai_fc_params_t *p = st->p;
    int m = p->season;
    uint32_t t = st->t, ph = st->ph;
    float a = p->alpha;
    if (p->kind == SAI_FC_THETA) {                 /* running slope of y on t (double: no drift on long streams) */
        double tf = st->wn, n = tf + 1.0, yd = (double)y;
        double dt = tf - st->mt;
        double mt = st->mt + dt / n;
        double my = st->my + (yd - st->my) / n;
        st->cty = st->cty + dt * (yd - my);
        st->vt = st->vt + dt * (tf - mt);
        st->mt = mt; st->my = my; st->wn = n;
    }
    st->last = y;
    if (t < 0xFFFFFFFFu) st->t = t + 1;            /* saturate: a wrap would re-run the initialisation */
    st->ph = (m > 1 && ph + 1u < (uint32_t)m) ? ph + 1u : 0u;
    if (m > 1 && t < (uint32_t)m) {                /* the first season initialises the state */
        st->s[t] = y;
        if (t == (uint32_t)m - 1) {
            float sum = 0.0f;
            for (int i = 0; i < m; i++) sum += st->s[i];
            float lv = sum / (float)m;
            st->l = lv;
            if (is_mul(p)) {
                float dv = safe_div(lv);
                for (int i = 0; i < m; i++) st->s[i] = st->s[i] / dv;
            } else {
                for (int i = 0; i < m; i++) st->s[i] = st->s[i] - lv;
            }
        }
        return;
    }
    if (m == 1 && t == 0) { st->l = y; return; }
    int i = (int)ph;                               /* = t mod m */
    float si = m > 1 ? st->s[i] : 0.0f, ln, bn = st->b;
    if (p->kind == SAI_FC_THETA) {
        ln = a * (y - si) + (1.0f - a) * st->l;
        st->decay = st->decay * (1.0f - a);
    } else {
        float ph = p->trend == SAI_FC_TREND_DAMPED ? p->phi : 1.0f;
        if (is_mul(p)) ln = a * (y / safe_div(si)) + (1.0f - a) * (st->l + ph * st->b);
        else ln = a * (y - si) + (1.0f - a) * (st->l + ph * st->b);
        if (p->trend != SAI_FC_TREND_NONE) bn = p->beta * (ln - st->l) + (1.0f - p->beta) * ph * st->b;
    }
    if (m > 1) {
        if (is_mul(p)) st->s[i] = p->gamma * (y / safe_div(ln)) + (1.0f - p->gamma) * si;
        else st->s[i] = p->gamma * (y - ln) + (1.0f - p->gamma) * si;
    }
    st->l = ln; st->b = bn;
}

static int fc_ready(const sai_fc_state_t *st) {
    int m = st->p->season;
    return st->t >= (uint32_t)(m > 1 ? m : 1);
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
    float b0 = st->vt > 0.0 ? (float)(st->cty / st->vt) : 0.0f, cum = 0.0f, phh = 1.0f;
    for (int h = 1; h <= H; h++) {
        float sh = m > 1 ? st->s[(st->ph + (uint32_t)h - 1) % (uint32_t)m] : 0.0f;
        if (p->kind == SAI_FC_THETA) {
            out[h - 1] = st->l + b0 / 2.0f * ((float)(h - 1) + 1.0f / a - st->decay / a) + sh;
        } else {
            phh = phh * ph;
            cum = cum + phh * st->b;
            out[h - 1] = is_mul(p) ? (st->l + cum) * sh : st->l + cum + sh;
        }
    }
}

int sai_fc_bank_init(sai_fc_bank_t *bk, int n, const sai_fc_params_t *params, sai_fc_state_t *st, float *seasons,
                     float *score, uint8_t *seen, float lam, int combine) {
    if (!bk || n < 1 || !params || !st || !seasons || !score || !seen || combine < 0 || combine > 1) return -1;
    bk->n = n; bk->params = params; bk->st = st; bk->score = score; bk->seen = seen;
    bk->lam = lam; bk->combine = combine;
    float *s = seasons;
    for (int i = 0; i < n; i++) {
        if (sai_fc_init(&st[i], &params[i], s)) return -1;
        s += params[i].season;
        score[i] = 0.0f;
        seen[i] = 0;
    }
    return 0;
}

void sai_fc_bank_update(sai_fc_bank_t *bk, float y) {
    for (int i = 0; i < bk->n; i++) {
        sai_fc_state_t *st = &bk->st[i];
        if (fc_ready(st)) {                        /* the member's one-step forecast, before it sees y */
            float f;
            sai_fc_forecast(st, 1, &f);
            float e = y - f;
            e = e < 0.0f ? -e : e;
            bk->score[i] = bk->seen[i] ? bk->lam * bk->score[i] + (1.0f - bk->lam) * e : e;
            bk->seen[i] = 1;
        }
        sai_fc_update(st, y);
    }
}

int sai_fc_bank_forecast(const sai_fc_bank_t *bk, int H, float *out, float *tmp) {
    if (bk->combine == 1 && tmp) {
        float tot = 0.0f;
        for (int h = 0; h < H; h++) out[h] = 0.0f;
        for (int i = 0; i < bk->n; i++) {
            if (!bk->seen[i]) continue;
            float s = bk->score[i] > 1e-12f ? bk->score[i] : 1e-12f;
            float w = 1.0f / (s * s);
            sai_fc_forecast(&bk->st[i], H, tmp);
            for (int h = 0; h < H; h++) out[h] = out[h] + w * tmp[h];
            tot = tot + w;
        }
        if (tot > 0.0f) {
            for (int h = 0; h < H; h++) out[h] = out[h] / tot;
            return -1;
        }
    }
    int best = 0, any = 0;
    for (int i = 0; i < bk->n; i++)
        if (bk->seen[i] && (!any || bk->score[i] < bk->score[best])) { best = i; any = 1; }
    sai_fc_forecast(&bk->st[best], H, out);
    return best;
}

int sai_fc_bank_residual(sai_fc_bank_t *bk, float y, float *r) {
    int best = -1, ok = 0;
    for (int i = 0; i < bk->n; i++)
        if (bk->seen[i] && (best < 0 || bk->score[i] < bk->score[best])) best = i;
    if (best >= 0 && fc_ready(&bk->st[best])) {
        float f;
        sai_fc_forecast(&bk->st[best], 1, &f);
        float s = bk->score[best] > 1e-9f ? bk->score[best] : 1e-9f;
        *r = (y - f) / s;
        ok = 1;
    }
    sai_fc_bank_update(bk, y);
    return ok;
}

float sai_fc_bank_anomaly(sai_fc_bank_t *bk, float y) {
    float r;
    if (!sai_fc_bank_residual(bk, y, &r)) return -1.0f;
    return r < 0.0f ? -r : r;
}

void sai_fc_cusum_init(sai_fc_cusum_t *c, float k, float h) { c->k = k; c->h = h; c->gp = 0.0f; c->gn = 0.0f; }

int sai_fc_cusum_update(sai_fc_cusum_t *c, float r) {
    float gp = c->gp + r - c->k, gn = c->gn - r - c->k;
    c->gp = gp > 0.0f ? gp : 0.0f;
    c->gn = gn > 0.0f ? gn : 0.0f;
    int a = c->gp > c->h ? 1 : c->gn > c->h ? -1 : 0;
    if (a) { c->gp = 0.0f; c->gn = 0.0f; }
    return a;
}
