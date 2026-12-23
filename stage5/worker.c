// CPU side of host_bench: a pool that waits for a request, computes, and signals. Built by round_trip.py.
#include <immintrin.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { DIM = 2048, FFN = 1024 };
static float *req, *resp; static volatile int32_t *bell; static _Atomic uint64_t *flag;      // bell[0]: request, bell[16]: answer
static int layers, width, threads, delay_us, experts, pool_n; static const uint16_t *weights;
static _Atomic int posted, gen, left, stop, turn; static pthread_t th[64]; static float hid[8 * 2 * FFN];
static const float *job_x; static float *job_y; static int job_e;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static inline __m256 bf(const uint16_t *p) { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p)), 16)); }
static float dot(const uint16_t *w, const float *x, int n) {
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    for (int i = 0; i < n; i += 32) {
        a = _mm256_fmadd_ps(bf(w + i), _mm256_loadu_ps(x + i), a); b = _mm256_fmadd_ps(bf(w + i + 8), _mm256_loadu_ps(x + i + 8), b);
        c = _mm256_fmadd_ps(bf(w + i + 16), _mm256_loadu_ps(x + i + 16), c); d = _mm256_fmadd_ps(bf(w + i + 24), _mm256_loadu_ps(x + i + 24), d);
    }
    a = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
    float s[8]; _mm256_storeu_ps(s, a); return s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
}
extern float expf(float);
static void part(int phase, int t) {                              // one thread's share: phase 0 = gate and up, 1 = down
    int n = phase ? DIM : 2 * FFN, a = n * t / threads, b = n * (t + 1) / threads;
    const uint16_t *w = weights + (size_t)job_e * (3 * DIM * FFN) + (phase ? 2 * FFN * DIM : 0);
    if (!phase) for (int i = a; i < b; i++) hid[i] = dot(w + (size_t)i * DIM, job_x, DIM);
    else for (int i = a; i < b; i++) job_y[i] += dot(w + (size_t)i * FFN, hid, FFN);
}
static _Atomic int phase_now;
static void run_phase(int phase) {
    atomic_store(&phase_now, phase); atomic_store(&left, threads - 1); atomic_fetch_add(&gen, 1); part(phase, 0);
    while (atomic_load(&left)) _mm_pause();
}
static void expert(const float *x, float *y, int e) {
    job_x = x; job_y = y; job_e = e; run_phase(0);
    for (int i = 0; i < FFN; i++) hid[i] = hid[i] / (1 + expf(-hid[i])) * hid[FFN + i];
    run_phase(1);
}
static void serve(int value) {
    int l = (value - 1) % layers; float *x = req + l * width, *y = resp + l * width; double t = now();
    if (experts) { memset(y, 0, width * 4); for (int i = 0; i < experts; i++) expert(x, y, atomic_fetch_add(&turn, 1) % pool_n); }
    else for (int i = 0; i < width; i++) y[i] = 1 + 0 * x[i];
    while (now() - t < delay_us) _mm_pause();
    atomic_thread_fence(memory_order_release); bell[16] = value; atomic_store_explicit(flag, (uint64_t)value, memory_order_release);
}
static void *head(void *_) {
    int last = 0;
    while (!atomic_load(&stop)) {
        int a = atomic_load(&posted), b = bell[0], v = a > b ? a : b;
        if (v > last) { atomic_thread_fence(memory_order_acquire); last++; serve(last); } else _mm_pause();
    }
    return _;
}
static void *hand(void *p) {
    int t = (int)(intptr_t)p, seen = 0;
    while (!atomic_load(&stop)) if (atomic_load(&gen) != seen) { seen++; part(atomic_load(&phase_now), t); atomic_fetch_sub(&left, 1); } else _mm_pause();
    return p;
}
void on_queue(void *ud) { atomic_fetch_add(&posted, 1); (void)ud; }      // runs on the driver's thread when the queue gets here
void start(float *q, float *r, volatile int32_t *b, void *f, int L, int w, int T, const uint16_t *weight, int pool) {
    req = q; resp = r; bell = b; flag = f; layers = L; width = w; threads = T; weights = weight; pool_n = pool;
    stop = posted = gen = left = 0; bell[0] = bell[16] = bell[32] = 0;
    pthread_create(&th[0], 0, head, 0); for (int t = 1; t < T; t++) pthread_create(&th[t], 0, hand, (void *)(intptr_t)t);
}
void work(int us, int n) { delay_us = us; experts = n; }
void finish(void) { stop = 1; for (int t = 0; t < threads; t++) pthread_join(th[t], 0); }
void single(const float *x, float *y, int e) { memset(y, 0, DIM * 4); expert(x, y, e); }
