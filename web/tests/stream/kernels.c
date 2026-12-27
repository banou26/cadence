/* SPDX-License-Identifier: LGPL-2.1-or-later */
/* Compares each vector function of decoder/hevc.c with FFmpeg's own C function, on random and on extreme input.
 * tests/stream/kernels.test.ts runs it. decoder/build.sh builds it. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* FFmpeg's table stays as its C code fills it. The vector functions go into a second one. */
#define ff_hevc_dsp_init_wasm vector_init
#include "../../decoder/hevc.c"
#undef ff_hevc_dsp_init_wasm
void ff_hevc_dsp_init_wasm(HEVCDSPContext *c, const int bits) {}

#define EXPORT(name) __attribute__((export_name(name)))
#define STRIDE 320
#define ROWS_MAX 96

static HEVCDSPContext plain, vector;
static uint32_t state = 1;
static uint32_t random32(void) { return state = state * 1664525u + 1013904223u, state ^ state >> 15; }

/* What a case looked like when it failed, for the message. */
static int seen[8];
EXPORT("detail") int detail(int n) { return seen[n]; }
static int failed(int a, int b, int c, int d, int e, int f, int g, int h) {
    seen[0] = a, seen[1] = b, seen[2] = c, seen[3] = d, seen[4] = e, seen[5] = f, seen[6] = g, seen[7] = h;
    return -1;
}

static int same(const void *a, const void *b, int n) {
    const uint8_t *p = a, *q = b;
    for (int i = 0; i < n; i++) if (p[i] != q[i]) return 0;
    return 1;
}

static _Alignas(16) uint8_t source[STRIDE * ROWS_MAX], a[STRIDE * ROWS_MAX], b[STRIDE * ROWS_MAX];
static _Alignas(16) int16_t other[MAX_PB_SIZE * (MAX_PB_SIZE + 1)], pa[MAX_PB_SIZE * (MAX_PB_SIZE + 1)], pb[MAX_PB_SIZE * (MAX_PB_SIZE + 1)];

static void sample(uint8_t *p, int i, int v, int bits) { if (bits > 8) ((uint16_t *)p)[i] = v; else p[i] = v; }

/* Random samples, only the lowest and the highest one, or the pattern that takes a filter to one of its ends. */
static void fill(int style, int bits, const int8_t *f, const int8_t *g, int tap) {
    const int most = (1 << bits) - 1, width = STRIDE / SIZE(bits);
    for (int y = 0; y < ROWS_MAX; y++) for (int x = 0; x < width; x++) {
        const uint32_t r = random32();
        int v = r & most;
        if (style == 1) v = r & 1024 ? most : 0;
        if (style >= 2) {
            const int across = f[(x + tap) & 7] < 0, down = g[(y + tap) & 7] < 0;
            v = (across ^ down ^ (style & 1)) ? 0 : most;
        }
        sample(source, y * width + x, v, bits);
    }
}

typedef void (*Put)(int16_t *, const uint8_t *, ptrdiff_t, int, intptr_t, intptr_t, int);
typedef void (*Uni)(uint8_t *, ptrdiff_t, const uint8_t *, ptrdiff_t, int, intptr_t, intptr_t, int);
typedef void (*UniW)(uint8_t *, ptrdiff_t, const uint8_t *, ptrdiff_t, int, int, int, int, intptr_t, intptr_t, int);
typedef void (*Bi)(uint8_t *, ptrdiff_t, const uint8_t *, ptrdiff_t, const int16_t *, int, intptr_t, intptr_t, int);
typedef void (*BiW)(uint8_t *, ptrdiff_t, const uint8_t *, ptrdiff_t, const int16_t *, int, int, int, int, int, intptr_t, intptr_t, int);

static const int widths[] = { 2, 4, 6, 8, 12, 16, 24, 32, 48, 64 };

/* Every width of a block, every height, every fraction, each of the five outputs. Returns the number of compared
 * blocks, or -1. */
EXPORT("motion")
int motion(int bits, int is_chroma, int kind, int seed) {
    int count = 0;
    state = seed * 2654435761u + 1;
    ff_hevc_dsp_init(&plain, bits);
    ff_hevc_dsp_init(&vector, bits);
    vector_init(&vector, bits);
    const int fractions = is_chroma ? 8 : 4;
    static int8_t eight[8][8];
    for (int i = 0; i < fractions; i++) for (int j = 0; j < 8; j++)
        eight[i][j] = is_chroma ? (j < 4 ? ff_hevc_epel_filters[i][j] : 0) : ff_hevc_qpel_filters[i][j];
    for (int i = is_chroma ? 0 : 1; i < 10; i++) for (int my = 0; my < fractions; my++) for (int mx = 0; mx < fractions; mx++) {
        const int w = widths[i];
        if (!is_chroma && w == 6) continue;
        for (int h = 2; h <= 64; h += h < 16 ? 2 : h < 32 ? 8 : 16) {
            const uint32_t r = random32();
            const int style = r % 5, denom = (r >> 8) % 8, tap = (r >> 11) & 7;
            const int extreme = (r >> 14) % 3 == 0;
            const int w0 = (1 << denom) + (extreme ? (r >> 16 & 1 ? 127 : -128) : (int8_t)(r >> 17)),
                      w1 = (1 << denom) + (extreme ? (r >> 25 & 1 ? 127 : -128) : (int8_t)(r >> 24));
            const int ox = extreme ? (r >> 26 & 1 ? 127 : -128) : (int8_t)random32();
            const int x0 = 8 + ((r >> 27) & 7), d0 = SIZE(bits) * (16 + ((r >> 28) & 7));
            fill(style, bits, eight[mx], eight[my], tap);
            const uint8_t *src = source + 8 * STRIDE + x0 * SIZE(bits);
            /* The first reference went through the same kind of filter, so its values come from one. */
            for (int n = 0; n < MAX_PB_SIZE * (MAX_PB_SIZE + 1); n++) {
                const uint32_t q = random32();
                other[n] = style == 1 ? (q & 4096 ? 32767 : -16880) : style == 2 ? (q >> 8) % 28645 - 6138 : (int16_t)(q >> 9);
            }
            memset(a, 0x5a, sizeof a), memset(b, 0x5a, sizeof b);
            memset(pa, 0x5a, sizeof pa), memset(pb, 0x5a, sizeof pb);
#define CALL(type, name, ...) do { \
                ((type)(is_chroma ? plain.put_hevc_epel ## name : plain.put_hevc_qpel ## name)[i][!!my][!!mx])(TO_A, __VA_ARGS__); \
                ((type)(is_chroma ? vector.put_hevc_epel ## name : vector.put_hevc_qpel ## name)[i][!!my][!!mx])(TO_B, __VA_ARGS__); \
            } while (0)
#define TO_A a + d0, STRIDE
#define TO_B b + d0, STRIDE
            if (kind == UNI) CALL(Uni, _uni, src, STRIDE, h, mx, my, w);
            else if (kind == UNI_W) CALL(UniW, _uni_w, src, STRIDE, h, denom, w0, ox, mx, my, w);
            else if (kind == BI) CALL(Bi, _bi, src, STRIDE, other, h, mx, my, w);
            else if (kind == BI_W) CALL(BiW, _bi_w, src, STRIDE, other, h, denom, w0, w1, 2 * ox, mx, my, w);
#undef TO_A
#undef TO_B
#define TO_A pa
#define TO_B pb
            else {
                CALL(Put, , src, STRIDE, h, mx, my, w);
                /* This is a scratch block. What lies past the width of the block does not count. */
                for (int y = 0; y < h; y++) if (!same(pa + y * MAX_PB_SIZE, pb + y * MAX_PB_SIZE, 2 * w))
                    return failed(w, h, mx, my, style, y, 0, 0);
            }
#undef TO_A
#undef TO_B
            if (!same(a, b, sizeof a)) return failed(w, h, mx, my, style, denom, w0, w1);
            count++;
        }
    }
    return count;
}

/* The order in which coefficients of an n by n block are coded: groups of 4 by 4, and those by the same scan. */
static int order(int n, int scan, int (*at)[2]) {
    int sub[2][64][2], count = 0;
    for (int level = 0; level < 2; level++) {
        const int side = level ? n / 4 : 4;
        int m = 0;
        for (int i = 0; i < 2 * side - 1 && !scan; i++) for (int x = 0; x <= i; x++)
            if (x < side && i - x < side) sub[level][m][0] = x, sub[level][m++][1] = i - x;
        for (int i = 0; i < side * side && scan; i++)
            sub[level][i][scan == 2] = i % side, sub[level][i][scan != 2] = i / side;
    }
    for (int g = 0; g < n * n / 16; g++) for (int i = 0; i < 16; i++)
        at[count][0] = sub[1][g][0] * 4 + sub[0][i][0], at[count++][1] = sub[1][g][1] * 4 + sub[0][i][1];
    return count;
}

/* Each transform with each last coefficient that a stream can name, then the residual added to samples. */
EXPORT("transforms")
int transforms(int bits, int seed) {
    static int at[1024][2];
    static _Alignas(32) int16_t in[1024], x[1024], y[1024];
    int count = 0;
    state = seed * 2654435761u + 1;
    ff_hevc_dsp_init(&plain, bits);
    ff_hevc_dsp_init(&vector, bits);
    vector_init(&vector, bits);
    for (int size = 0; size < 4; size++) for (int scan = 0; scan < (size < 2 ? 3 : 1); scan++) {
        const int n = 4 << size, all = order(n, scan, at);
        for (int last = 0; last < all; last++) for (int style = 0; style < 4; style++) {
            const int lx = at[last][0], ly = at[last][1], most = lx > ly ? lx : ly;
            int limit = lx + ly + 4;
            if (most < 4) limit = 4;
            else if (most < 8) limit = limit < 8 ? limit : 8;
            else if (most < 12) limit = limit < 24 ? limit : 24;
            memset(in, 0, sizeof in);
            for (int i = 0; i <= last; i++) {
                const uint32_t r = random32();
                in[at[i][1] * n + at[i][0]] = style == 0 ? (int16_t)r : style == 1 ? (r & 256 ? 32767 : -32768)
                    : (r & 0x700 && i < last) ? 0 : (int16_t)r >> (style == 2 ? 8 : 0);
            }
            memcpy(x, in, sizeof x), memcpy(y, in, sizeof y);
            plain.idct[size](x, limit), vector.idct[size](y, limit);
            if (!same(x, y, 2 * n * n)) return failed(n, lx, ly, limit, style, scan, 0, 0);
            if (!size) {
                memcpy(x, in, sizeof x), memcpy(y, in, sizeof y);
                plain.transform_4x4_luma(x), vector.transform_4x4_luma(y);
                if (!same(x, y, 2 * n * n)) return failed(n, lx, ly, limit, style, scan, 1, 0);
            }
            for (int i = 0; i < STRIDE * ROWS_MAX / SIZE(bits); i++) {
                const uint32_t r = random32();
                sample(a, i, style == 1 ? (r & 4096 ? (1 << bits) - 1 : 0) : r & ((1 << bits) - 1), bits);
            }
            memcpy(b, a, sizeof a);
            if (style) memcpy(x, in, sizeof x);
            plain.add_residual[size](a + 4 * STRIDE + 24 * SIZE(bits), x, STRIDE);
            vector.add_residual[size](b + 4 * STRIDE + 24 * SIZE(bits), x, STRIDE);
            if (!same(a, b, sizeof a)) return failed(n, lx, ly, limit, style, scan, 2, 0);
            count++;
        }
    }
    return count;
}

/* What a loop filter did to the samples of half an edge: 0 nothing, 1 weak, 2 strong. */
static int filtered(const uint8_t *before, const uint8_t *after, ptrdiff_t along, ptrdiff_t across, int size) {
    int kind = 0;
    for (int line = 0; line < 4; line++) for (int i = -3; i < 3; i++) {
        const ptrdiff_t at = line * along + i * across;
        if (!same(before + at, after + at, size)) kind = FFMAX(kind, i == -3 || i == 2 ? 2 : 1);
    }
    return kind;
}

/* Deblocking of edges of every kind, then both sample offsets with every class, every width and every height. */
EXPORT("loops")
int loops(int bits, int seed) {
    static _Alignas(32) uint8_t wide[(2 * MAX_PB_SIZE + AV_INPUT_BUFFER_PADDING_SIZE) * (MAX_PB_SIZE + 2)];
    const int most = (1 << bits) - 1, size = SIZE(bits), width = STRIDE / size;
    int count = 0, kinds[2][3] = { 0 };
    state = seed * 2654435761u + 1;
    ff_hevc_dsp_init(&plain, bits);
    ff_hevc_dsp_init(&vector, bits);
    vector_init(&vector, bits);
    for (int n = 0; n < 40000; n++) {
        const uint32_t r = random32();
        const int upright = n & 1, x0 = 16, y0 = 8, noise = (r >> 4) % 9, jump = (int)((r >> 8) % 7) - 3, slope = (int)((r >> 12) % 5) - 2;
        const int32_t tc[2] = { (r >> 16) % 25, r & 1024 ? 0 : (r >> 21) % 25 };
        const int beta = (r >> 26) & 7 ? random32() % 65 : 64, base = random32() & 1 ? random32() & most : random32() & 1 ? most : 0;
        const uint8_t none[2] = { 0, 0 };
        for (int y = 0; y < 24; y++) for (int x = 0; x < 32; x++) {
            const int across = upright ? x - x0 : y - y0, half = (upright ? y - y0 : x - x0) >= 4;
            int v = base + (across * slope + (across >= 0 ? jump << (half ? 1 : bits - 8 + 1) : 0));
            v += noise ? (int)(random32() >> 8) % (noise == 8 ? most : noise << (half ? 0 : bits - 8)) : 0;
            sample(a, y * width + x, v < 0 ? 0 : v > most ? most : v, bits);
        }
        memcpy(b, a, 24 * STRIDE), memcpy(source, a, 24 * STRIDE);
        uint8_t *const p = a + y0 * STRIDE + x0 * size, *const q = b + y0 * STRIDE + x0 * size;
        (upright ? plain.hevc_v_loop_filter_luma : plain.hevc_h_loop_filter_luma)(p, STRIDE, beta, tc, none, none);
        (upright ? vector.hevc_v_loop_filter_luma : vector.hevc_h_loop_filter_luma)(q, STRIDE, beta, tc, none, none);
        if (!same(a, b, 24 * STRIDE)) return failed(upright, n, beta, tc[0], tc[1], noise, jump, slope);
        const ptrdiff_t along = upright ? STRIDE : size, across = upright ? size : STRIDE, at = y0 * STRIDE + x0 * size;
        for (int half = 0; half < 2; half++)
            kinds[upright][filtered(source + at + 4 * half * along, a + at + 4 * half * along, along, across, size)]++;
        count++;
    }
    for (int i = 0; i < 2; i++) for (int k = 0; k < 3; k++) if (kinds[i][k] < 1000) return failed(i, k, kinds[i][k], 0, 0, 0, 0, 0);

    const ptrdiff_t ss = 2 * MAX_PB_SIZE + AV_INPUT_BUFFER_PADDING_SIZE;
    const int largest = (1 << (bits - 5)) - 1;
    for (int w = 4; w <= 64; w += 4) for (int class = 0; class < 36; class++) for (int style = 0; style < 4; style++) {
        const int h = 1 + random32() % 64;
        int16_t offsets[5] = { 0 };
        for (int i = 1; i < 5; i++) offsets[i] = style & 1 ? (random32() & 64 ? largest : -largest) : (int)(random32() % (2 * largest + 1)) - largest;
        const int base = random32() & most;
        for (int i = 0; i < sizeof wide / size; i++) {
            const uint32_t r = random32() >> 7;
            const int v = style < 2 ? (int)(r & most) : base + (int)(r % 3) - 1;
            sample(wide, i, v < 0 ? 0 : v > most ? most : v, bits);
        }
        memset(a, 0x5a, sizeof a), memset(b, 0x5a, sizeof b);
        const uint8_t *const from = wide + ss + 32;
        uint8_t *const p = a + 4 * STRIDE + 64, *const q = b + 4 * STRIDE + 64;
        if (class < 32) {
            plain.sao_band_filter[(w - 1) / 16](p, from, STRIDE, ss, offsets, class, w, h);
            vector.sao_band_filter[(w - 1) / 16](q, from, STRIDE, ss, offsets, class, w, h);
        } else {
            plain.sao_edge_filter[(w - 1) / 16](p, from, STRIDE, offsets, class - 32, w, h);
            vector.sao_edge_filter[(w - 1) / 16](q, from, STRIDE, offsets, class - 32, w, h);
        }
        if (!same(a, b, sizeof a)) return failed(2, w, h, class, style, 0, 0, 0);
        count++;
    }
    return count;
}

/* The comparison of memory that FFmpeg's decision about edges relies on. */
EXPORT("compare")
int compare(int seed) {
    int count = 0;
    state = seed * 2654435761u + 1;
    for (int n = 0; n < 200; n++) for (int at = -1; at < n; at++) {
        const int offset = random32() % 8;
        for (int i = 0; i < n + 8; i++) a[i] = b[i] = random32();
        if (at >= 0) b[offset + at] ^= 1 << (random32() % 8);
        const int expected = at < 0 ? 0 : a[offset + at] < b[offset + at] ? -1 : 1, found = memcmp(a + offset, b + offset, n);
        if ((found > 0) - (found < 0) != expected) return failed(3, n, at, found, expected, 0, 0, 0);
        count++;
    }
    return count;
}

/* Runs one transform many times, for its speed, on a block whose last coefficient is (last, last). */
EXPORT("repeat_transform")
int repeat_transform(int which, int bits, int size, int last, int times) {
    static _Alignas(32) int16_t in[1024], x[1024];
    ff_hevc_dsp_init(&plain, bits);
    ff_hevc_dsp_init(&vector, bits);
    vector_init(&vector, bits);
    const int n = 4 << size, limit = last < 4 ? 4 : last < 8 ? 8 : 2 * last + 4;
    for (int i = 0; i < n * n; i++) in[i] = i % n + i / n <= 2 * (last | 3) ? (int8_t)random32() : 0;
    for (int i = 0; i < times; i++) {
        memcpy(x, in, 2 * n * n);
        (which ? &vector : &plain)->idct[size](x, limit);
    }
    return x[0];
}

/* Runs one filter many times, for its speed. */
EXPORT("repeat")
int repeat(int which, int bits, int is_chroma, int kind, int w, int h, int mx, int my, int times) {
    ff_hevc_dsp_init(&plain, bits);
    ff_hevc_dsp_init(&vector, bits);
    vector_init(&vector, bits);
    static const int8_t none[8];
    fill(0, bits, none, none, 0);
    const HEVCDSPContext *t = which ? &vector : &plain;
    int i = 0;
    while (widths[i] != w) i++;
    const uint8_t *src = source + 8 * STRIDE + 16;
#define GET(name) (is_chroma ? t->put_hevc_epel ## name : t->put_hevc_qpel ## name)[i][!!my][!!mx]
    for (int n = 0; n < times; n++) {
        if (kind == PUT) GET()(pa, src, STRIDE, h, mx, my, w);
        else if (kind == UNI) GET(_uni)(a, STRIDE, src, STRIDE, h, mx, my, w);
        else if (kind == UNI_W) GET(_uni_w)(a, STRIDE, src, STRIDE, h, 6, 60, 3, mx, my, w);
        else if (kind == BI) GET(_bi)(a, STRIDE, src, STRIDE, other, h, mx, my, w);
        else GET(_bi_w)(a, STRIDE, src, STRIDE, other, h, 6, 60, 70, 3, mx, my, w);
    }
    return a[0] + pa[0];
}
