/* Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE. */
/* SAI HIL harness for a package with a C feature front end: raw sensor windows (baked in) go through the package's
   own example firmware (main_example.c: sai_frontend / sai_frontend_push, then sai_model_run) on the MCU, so the
   board checks front end + model bit-exactly and times them apart. Line protocol (as sai_hil.c, plus CYCFE):

     SAI-HIL 1 <n_vectors> <in_bytes> <out_bytes>
     CFG <port configuration>
     OUT <i> <hex bytes>              model output of raw window i (server checks it bit-exactly)
     CYCFE <median> <min> <max>       front end of window 0 (streaming: every push of the window), 31 runs
     CYC <median> <min> <max>         model of window 0
     STACK <bytes>                    painted stack high-water mark of front end + model
     DONE <status>                                                                                       */
#include <stdint.h>
#include <stddef.h>
#include "model/sai_model.h"
#include "sai_hil_port.h"
#include "hil_fe_vectors.h"   /* generated: SAI_FE_N, SAI_FE_C, SAI_FE_T, SAI_FE_INT16, SAI_FE_STREAM, sai_fe_raw */

#define REPS 31
#define WARMUP 3
#define PAINT 0xA5u

int sai_setup(void);
int sai_model_run(void);
const int8_t *sai_output(void);
#if SAI_FE_STREAM
int sai_frontend_push(const int16_t *sample);
#elif SAI_FE_INT16
int sai_frontend(const int16_t *raw);
#else
int sai_frontend(float *raw);
#endif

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
static void sort(uint32_t *a, int n) {
    for (int i = 1; i < n; i++) { uint32_t v = a[i]; int j = i; while (j && a[j - 1] > v) { a[j] = a[j - 1]; j--; } a[j] = v; }
}

#if !SAI_FE_STREAM && !SAI_FE_INT16
static float scratch[SAI_FE_C * SAI_FE_T];   /* the float front end may normalise its input in place */
#endif

/* stage window i's input (float: a copy the front end may normalise in place; not timed) */
static void prepare(uint32_t i) {
#if !SAI_FE_STREAM && !SAI_FE_INT16
    for (int k = 0; k < SAI_FE_C * SAI_FE_T; k++) scratch[k] = sai_fe_raw[i][k];
#else
    (void)i;
#endif
}

/* the front end on window i: 0 when the model input is ready */
static int frontend(uint32_t i) {
#if SAI_FE_STREAM
    int16_t s[SAI_FE_C];
    int r = 0;
    for (int t = 0; t < SAI_FE_T; t++) {
        for (int c = 0; c < SAI_FE_C; c++) s[c] = sai_fe_raw[i][c * SAI_FE_T + t];
        r = sai_frontend_push(s);
        if (r < 0) return -1;
    }
    return r == 1 ? 0 : -1;
#elif SAI_FE_INT16
    return sai_frontend(sai_fe_raw[i]);
#else
    (void)i;
    return sai_frontend(scratch);
#endif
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
__attribute__((noinline)) static uint32_t empty_call(void) { uint32_t t0 = port_cycles(); return port_cycles() - t0; }

static void report(const char *tag, uint32_t *t) {
    sort(t, REPS);
    puts_(tag); putu(t[REPS / 2]); port_putc(' '); putu(t[0]); port_putc(' '); putu(t[REPS - 1]); puts_("\n");
}

int main(void) {
    volatile uint8_t marker = 0;
    g_marker = (uint8_t *)&marker;
    port_init();
    puts_("SAI-HIL 1 "); putu(SAI_FE_N); port_putc(' '); putu(SAI_MODEL_INPUT0_BYTES); port_putc(' ');
    putu(SAI_MODEL_OUTPUT0_BYTES); puts_("\n");
    puts_("CFG "); puts_(port_config()); puts_(" frontend=1\n");
    if (sai_setup() != 0) { puts_("DONE init_failed\n"); port_exit(1); }

    port_quiet(1);
    paint_stack();
    for (uint32_t i = 0; i < SAI_FE_N; i++) {
        prepare(i);
        if (frontend(i) != 0) { puts_("DONE frontend_failed\n"); port_exit(1); }
        if (sai_model_run() < 0) { puts_("DONE invoke_failed\n"); port_exit(1); }
        const int8_t *o = sai_output();
        puts_("OUT "); putu(i); port_putc(' ');
        for (uint32_t k = 0; k < SAI_MODEL_OUTPUT0_BYTES; k++) puthex8((uint8_t)o[k]);
        puts_("\n");
    }
    uint32_t stack = stack_used();
    port_quiet(0);

#ifndef SAI_HIL_NO_TIMING          /* accuracy runs (many windows) skip the timing loops */
    uint32_t tf[REPS], tm[REPS], overhead = empty_call();
    for (int r = 0; r < WARMUP; r++) { prepare(0); frontend(0); sai_model_run(); }
    for (int r = 0; r < REPS; r++) {
        prepare(0);
        uint32_t t0 = port_cycles();
        frontend(0);
        uint32_t t1 = port_cycles();
        sai_model_run();
        uint32_t t2 = port_cycles();
        tf[r] = t1 - t0 > overhead ? t1 - t0 - overhead : 0;
        tm[r] = t2 - t1 > overhead ? t2 - t1 - overhead : 0;
    }
    report("CYCFE ", tf);
    report("CYC ", tm);
#endif
    puts_("STACK "); putu(stack); puts_("\n");
    puts_("DONE ok\n");
    port_exit(0);
    return 0;
}
