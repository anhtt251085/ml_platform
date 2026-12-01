/* Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE. */
/* HIL harness for an exported on-device forecaster (sai_forecast.c + sai_forecast_model.h + test_vectors.h): the
   development series goes through the forecaster sample by sample on the MCU, then the forecast of the next
   SAI_FORECAST_HORIZON samples is printed as float bytes (checked bit-exactly against the same C on the host).
   Line protocol as sai_hil.c:

     SAI-HIL 1 1 4 <4 * horizon>
     CFG <port configuration> forecaster=1
     OUT 0 <hex bytes of the forecast, float32 little-endian>
     CYC <mean> <min> <max>          cycles per sample (update + forecast), over the series
     STACK <bytes>
     DONE <status>                                                                                        */
#include <stdint.h>
#include <string.h>
#include "sai_hil_port.h"
#include "sai_forecast_model.h"
#include "test_vectors.h"

#define PAINT 0xA5u
extern uint8_t _stack_bottom[];

static void puts_(const char *s) { while (*s) port_putc(*s++); }
static void putu(uint32_t v) {
    char b[11]; int i = 10; b[i] = 0;
    do { b[--i] = (char)('0' + v % 10u); v /= 10u; } while (v);
    puts_(b + i);
}
static void puthex8(uint8_t v) {
    static const char h[] = "0123456789abcdef";
    port_putc(h[v >> 4]); port_putc(h[v & 15]);
}

static uint8_t *volatile g_marker;
__attribute__((noinline)) static void paint_stack(void) {
    uint8_t *p = _stack_bottom, *end = (uint8_t *)__builtin_frame_address(0) - 32;
    while (p < end) *p++ = PAINT;
}
static uint32_t stack_used(void) {
    uint8_t *p = _stack_bottom;
    while (p < g_marker && *p == PAINT) p++;
    return (uint32_t)(g_marker - p);
}

static float out[SAI_FORECAST_HORIZON];
#ifdef SAI_FORECAST_MEMBERS
static sai_fc_state_t st[SAI_FORECAST_MEMBERS];
static float seasons[SAI_FORECAST_SEASON_FLOATS], scores[SAI_FORECAST_MEMBERS], tmp[SAI_FORECAST_HORIZON];
static uint8_t seen[SAI_FORECAST_MEMBERS];
static sai_fc_bank_t bk;
#else
static float season[SAI_FORECAST_SEASON];
static sai_fc_state_t st1;
#endif

int main(void) {
    volatile uint8_t marker = 0;
    g_marker = (uint8_t *)&marker;
    port_init();
    puts_("SAI-HIL 1 1 4 "); putu(4u * SAI_FORECAST_HORIZON); puts_("\n");
    puts_("CFG "); puts_(port_config()); puts_(" forecaster=1\n");
#ifdef SAI_FORECAST_MEMBERS
    if (sai_fc_bank_init(&bk, SAI_FORECAST_MEMBERS, sai_forecast_bank, st, seasons, scores, seen, SAI_FORECAST_LAM,
                         SAI_FORECAST_COMBINE)) { puts_("DONE init_failed\n"); port_exit(1); }
#else
    if (sai_fc_init(&st1, &sai_forecast_params, season)) { puts_("DONE init_failed\n"); port_exit(1); }
#endif
    port_quiet(1);
    paint_stack();
    uint32_t lo = 0xFFFFFFFFu, hi = 0;
    uint64_t total = 0;                 /* 64 bits: a long series overflows a 32-bit sum */
    for (int i = 0; i < SAI_TV_N; i++) {
        uint32_t t0 = port_cycles();
#ifdef SAI_FORECAST_MEMBERS
        sai_fc_bank_update(&bk, sai_tv_series[i]);
        sai_fc_bank_forecast(&bk, SAI_FORECAST_HORIZON, out, tmp);
#else
        sai_fc_update(&st1, sai_tv_series[i]);
        sai_fc_forecast(&st1, SAI_FORECAST_HORIZON, out);
#endif
        uint32_t dt = port_cycles() - t0;
        total += dt;
        if (dt < lo) lo = dt;
        if (dt > hi) hi = dt;
    }
    uint32_t stack = stack_used();
    port_quiet(0);
    puts_("OUT 0 ");
    uint8_t b[4 * SAI_FORECAST_HORIZON];
    memcpy(b, out, sizeof b);
    for (unsigned k = 0; k < sizeof b; k++) puthex8(b[k]);
    puts_("\n");
    puts_("CYC "); putu((uint32_t)(total / SAI_TV_N)); port_putc(' '); putu(lo); port_putc(' '); putu(hi); puts_("\n");
    puts_("STACK "); putu(stack); puts_("\n");
    puts_("DONE ok\n");
    port_exit(0);
    return 0;
}
