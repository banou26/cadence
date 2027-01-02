/* SPDX-License-Identifier: LGPL-2.1-or-later */
/* Compares AVC and HEVC vector functions and arithmetic readers
 * with FFmpeg's C code on random and extreme input. tests/stream/kernels.test.ts
 * runs it. decoder/build.sh builds it. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../../decoder/residual.c"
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
            if (kind == UNI_W || kind == BI_W) {
                const int unit = 1 << denom;
                const int cases[][3] = {
                    { unit, unit, 0 }, { unit - 1, unit, 0 }, { unit, unit, 1 },
                    { unit, unit - 1, 0 }, { unit, unit, -1 }, { unit, unit, 2 },
                };
                const int total = kind == UNI_W ? 3 : FF_ARRAY_ELEMS(cases);
                for (int t = 0; t < total; t++) {
                    const int left = cases[t][0], right = cases[t][1], offset = cases[t][2];
                    if (kind == UNI_W) CALL(UniW, _uni_w, src, STRIDE, h, denom, left, offset, mx, my, w);
                    else CALL(BiW, _bi_w, src, STRIDE, other, h, denom, left, right, offset, mx, my, w);
                    if (!same(a, b, sizeof a)) return failed(w, h, mx, my, denom, left, right, offset);
                    count++;
                }
            }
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
            /* The next row can overwrite the preceding row's second vector. */
            if (kind == UNI_W && !mx && !my && w >= 16 && h == 2) {
                memcpy(a, source, sizeof a);
                memcpy(b, source, sizeof b);
                const int dst = STRIDE + 8 * SIZE(bits), unit = 1 << denom;
                const Output out = uni_to(a + dst, STRIDE, bits, 0, denom, unit, 0);
                pixels(&out, a + 2 * STRIDE, STRIDE, w, h, bits, UNI_W);
                (is_chroma ? vector.put_hevc_epel_uni_w : vector.put_hevc_qpel_uni_w)[i][0][0](
                    b + dst, STRIDE, b + 2 * STRIDE, STRIDE, h, denom, unit, 0, 0, 0, w);
                if (!same(a, b, sizeof a)) return failed(w, h, mx, my, bits, denom, unit, dst);
            }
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
    /* End each input at the last byte of Wasm memory in turn so
     * reading more than four samples on the last row traps. */
    const uintptr_t page = __builtin_wasm_memory_grow(0, 1);
    if (page == UINTPTR_MAX) return failed(4, 0, 0, 0, 0, 0, 3, 0);
    const uintptr_t end = (page + 1) * 65536;
    const int stride = 5 * SIZE(bits), bytes = 19 * SIZE(bits);
    for (int last = 0; last < 2; last++) {
        uint8_t *dst = last ? (uint8_t *)(end - bytes) : b;
        int16_t *r = last ? in : (int16_t *)(end - 16 * sizeof(int16_t));
        memset(a, 0x5a, bytes);
        for (int i = 0; i < 16; i++) {
            sample(a, i + i / 4, (1 << (bits - 1)) + 3 * i, bits);
            r[i] = i == 0 ? INT16_MIN : i == 15 ? INT16_MAX : i - 10;
        }
        memcpy(dst, a, bytes);
        plain.add_residual[0](a, r, stride);
        vector.add_residual[0](dst, r, stride);
        if (!same(a, dst, bytes)) return failed(4, 0, 0, 0, 0, 0, 3, last);
        count++;
    }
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
            int v = base + (across * slope + (across >= 0 ? jump * (1 << (half ? 1 : bits - 8 + 1)) : 0));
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

/* What a reader of coefficients hands over: the coefficients, to which transform with which limit, and where the result goes. */
typedef struct Heard { int transform, limit, size; const uint8_t *dst; int16_t c[32 * 32]; } Heard;
static Heard heard[2], *now;
static void hear(int transform, int limit, const int16_t *c, int count) { now->transform = transform, now->limit = limit, memcpy(now->c, c, 2 * count); }
static void hear_skip(int16_t *c, int16_t log2_size) { hear(1, log2_size, c, 1 << 2 * log2_size); }
static void hear_sine(int16_t *c) { hear(2, 0, c, 16); }
#define HEAR(i)                                                     \
static void hear_flat_ ## i(int16_t *c) { hear(3 + i, 0, c, 1); }   \
static void hear_cosine_ ## i(int16_t *c, int most) { hear(7 + i, most, c, 16 << 2 * i); } \
static void hear_add_ ## i(uint8_t *dst, const int16_t *c, ptrdiff_t stride) { now->size = i, now->dst = dst; }
HEAR(0) HEAR(1) HEAR(2) HEAR(3)

static int between(int least, int most) { return least + (int)(random32() % (most - least + 1)); }

/* Blocks of every size, kind and scan, a few in a row from the same bits, read by both readers. They have to hand over the
 * same and leave the arithmetic decoder and its contexts in the same state. */
EXPORT("coefficients")
int coefficients(int seed) {
    static HEVCContext stream;
    static HEVCFrame current;
    static AVFrame picture;
    static HEVCSPS sps;
    static HEVCPPS pps;
    static HEVCLocalContext readers[2];
    int count = 0;
    state = seed * 2654435761u + 1;
    av_log_set_level(AV_LOG_QUIET);
    stream.cur_frame = &current, current.f = &picture, pps.sps = &sps, sps.chroma_format_idc = 1;
    for (int i = 0; i < 3; i++) picture.data[i] = b + 8192 * i, picture.linesize[i] = i ? 64 : 128, sps.hshift[i] = sps.vshift[i] = i > 0;
    stream.hevcdsp = (HEVCDSPContext){ .dequant = hear_skip, .transform_4x4_luma = hear_sine, .idct_dc = { hear_flat_0, hear_flat_1, hear_flat_2, hear_flat_3 },
        .idct = { hear_cosine_0, hear_cosine_1, hear_cosine_2, hear_cosine_3 }, .add_residual = { hear_add_0, hear_add_1, hear_add_2, hear_add_3 } };
    for (int n = 0; n < 20000; n++) {
        const int bits = between(4, 5) * 2;
        sps.bit_depth = bits, sps.qp_bd_offset = 6 * (bits - 8), sps.pixel_shift = bits > 8;
        sps.scaling_list_enabled = between(0, 2) == 0, pps.scaling_list_data_present_flag = between(0, 1);
        for (int i = 0; i < sizeof(ScalingList); i++) ((uint8_t *)&sps.scaling_list)[i] = random32(), ((uint8_t *)&pps.scaling_list)[i] = random32();
        pps.transform_skip_enabled_flag = between(0, 1), pps.log2_max_transform_skip_block_size = between(2, 5), pps.sign_data_hiding_flag = between(0, 3) > 0;
        pps.cb_qp_offset = between(-12, 12), pps.cr_qp_offset = between(-12, 12), stream.sh.slice_cb_qp_offset = between(-12, 12), stream.sh.slice_cr_qp_offset = between(-12, 12);

        /* The arithmetic decoder at any place in a stream, with 1 to 16 bits read ahead. With its offset at the end of the
         * range and ones in the data all bins without a context are ones, which makes the longest levels. */
        HEVCLocalContext *const lc = readers;
        CABACContext *const cc = &lc->cc;
        const int ones = between(0, 3) == 0 ? between(8, 48) : 0, ahead = between(1, 16), mask = (1 << ahead) - 1, skew = between(0, 2);
        for (int i = 0; i < 2048; i++) a[i] = i < ones ? 255 : random32() >> 8;
        cc->bytestream = a + between(0, 1), cc->bytestream_end = cc->bytestream + between(4, between(0, 1) ? 40 : 1500);
        cc->range = between(256, 510);
        cc->low = (ones ? cc->range - 1 : between(0, cc->range - 1)) << (CABAC_BITS + 1) | (ones ? mask : random32() & mask) << (CABAC_BITS + 1 - ahead) | 1 << (CABAC_BITS - ahead);
        for (int i = 0; i < HEVC_CONTEXTS; i++) lc->cabac_state[i] = skew ? 100 * (skew - 1) + between(0, 25) : between(0, 125);
        lc->parent = &stream;
        readers[1] = readers[0];

        for (int block = between(1, 12); block > 0; block--) {
            const int c_idx = between(0, 2), log2_size = between(2, c_idx ? 4 : 5), intra = between(0, 1), scan = intra && log2_size < 4 ? between(0, 2) : SCAN_DIAG;
            const int qp = between(-sps.qp_bd_offset, 51), cb = between(-12, 12), cr = between(-12, 12), x0 = 32 * between(0, 1), y0 = 32 * between(0, 1);
            memset(heard, 0, sizeof heard);
            for (int i = 0; i < 2; i++) {
                HEVCLocalContext *const r = &readers[i];
                now = &heard[i];
                r->qp_y = qp, r->cu.pred_mode = intra ? MODE_INTRA : MODE_INTER, r->tu.cu_qp_offset_cb = cb, r->tu.cu_qp_offset_cr = cr;
                memset(c_idx ? r->edge_emu_buffer2 : r->edge_emu_buffer, 0x5a, 2 * 32 * 32);
                (i ? ff_hevc_hls_residual_coding : plain_residual_coding)(r, &pps, x0, y0, log2_size, scan, c_idx);
            }
            const CABACContext *const p = &readers[0].cc, *const q = &readers[1].cc;
            if (!same(&heard[0], &heard[1], sizeof *heard)) return failed(4, n, bits, log2_size, scan, c_idx, intra, heard[0].transform);
            if (p->low != q->low || p->range != q->range || p->bytestream != q->bytestream || !same(readers[0].cabac_state, readers[1].cabac_state, HEVC_CONTEXTS))
                return failed(5, n, bits, log2_size, scan, c_idx, intra, q->bytestream_end - q->bytestream);
            count++;
        }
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

#include "../../decoder/avc.c"

/* Compare the 8-bit tables with FFmpeg's originals, including the destination
 * around each block. The reference functions must actually be replaced. */
EXPORT("avc")
int avc(int kind, int seed) {
    enum { bytes = 64 * 24 };
    state = seed * 2654435761u + 1;
    int count = 0;
    if (kind < 2) {
        H264QpelContext q[2];
        H264ChromaContext c[2];
        scalar_luma_init(q, 8), ff_h264qpel_init(q + 1, 8);
        scalar_chroma_init(c, 8), ff_h264chroma_init(c + 1, 8);
        for (int n = 0; n < 40; n++) {
            const int stride = 32 + 8 * (n % 5), shift = n % 8;
            const uint8_t *src = source + 4 * stride + 3 + shift;
            for (int i = 0; i < bytes; i++) {
                const int x = i % stride % 6, y = i / stride % 6;
                const int edge = (x == 1 || x == 4) ^ (y == 1 || y == 4);
                source[i] = n < 8 ? random32() : n < 16 ? 255 * (random32() & 1) :
                            n < 24 ? 255 * edge : n < 32 ? 255 * !edge : (n & 1) * 255;
                a[i] = b[i] = random32();
            }
            for (int index = 0; index < 2; index++) for (int avg = 0; avg < 2; avg++) {
                if (!kind) {
                    for (int f = 0; f < 16; f++) {
                        const qpel_mc_func plain = (avg ? q[0].avg_h264_qpel_pixels_tab : q[0].put_h264_qpel_pixels_tab)[index][f];
                        const qpel_mc_func fast = (avg ? q[1].avg_h264_qpel_pixels_tab : q[1].put_h264_qpel_pixels_tab)[index][f];
                        plain(a + 2 * stride, src, stride);
                        fast(b + 2 * stride, src, stride);
                        if (plain == fast || !same(a, b, bytes)) return failed(kind, n, index, avg, f, shift, stride, 0);
                        count++;
                    }
                } else {
                    const h264_chroma_mc_func plain = (avg ? c[0].avg_h264_chroma_pixels_tab : c[0].put_h264_chroma_pixels_tab)[index];
                    const h264_chroma_mc_func fast = (avg ? c[1].avg_h264_chroma_pixels_tab : c[1].put_h264_chroma_pixels_tab)[index];
                    for (int f = 0; f < 64; f++) for (int h = 1; h <= 16; h *= 2) {
                        plain(a + 2 * stride, src, stride, h, f & 7, f >> 3);
                        fast(b + 2 * stride, src, stride, h, f & 7, f >> 3);
                        if (plain == fast || !same(a, b, bytes)) return failed(kind, n, index, avg, f, shift, stride, h);
                        count++;
                    }
                }
            }
        }
    } else {
        H264DSPContext plain, fast;
        scalar_dsp_init(&plain, 8, 1), ff_h264dsp_init(&fast, 8, 1);
        if (kind == 2 || kind == 5) {
            typedef void (*Edge)(uint8_t *, ptrdiff_t, int, int, int8_t *);
            const Edge ref[] = { kind == 2 ? plain.v_loop_filter_luma : plain.v_loop_filter_chroma,
                                 kind == 2 ? plain.h_loop_filter_luma : plain.h_loop_filter_chroma };
            const Edge simd[] = { kind == 2 ? fast.v_loop_filter_luma : fast.v_loop_filter_chroma,
                                  kind == 2 ? fast.h_loop_filter_luma : fast.h_loop_filter_chroma };
            if (ref[0] == simd[0] || ref[1] == simd[1])
                return failed(kind, -1, 0, 0, 0, 0, 0, 0);
            for (int n = 0; n < 8192; n++) {
                const int stride = n & 1 ? 48 : 32, start = 6 * stride + 16 + (kind == 5 ? n % 8 : 0);
                const int alpha = n % 4 ? between(0, 255) : 255, beta = n % 4 ? between(0, 18) : 255;
                int8_t tc[4];
                for (int k = 0; k < 4; k++) tc[k] = between(-1, kind == 2 ? 25 : 26);
                for (int i = 0; i < bytes; i++)
                    a[i] = b[i] = n % 3 == 0 ? random32() : n % 3 == 1 ? 255 * (random32() & 1) : between(120, 135);
                for (int h = 0; h < 2; h++) {
                    ref[h](a + start, stride, alpha, beta, tc);
                    simd[h](b + start, stride, alpha, beta, tc);
                    if (!same(a, b, bytes)) return failed(kind, n, stride, h, alpha, beta, tc[0], tc[1]);
                    count++;
                }
            }
        } else if (kind == 6 || kind == 7) {
            typedef void (*Intra)(uint8_t *, ptrdiff_t, int, int);
            const Intra ref[] = { kind == 6 ? plain.v_loop_filter_luma_intra : plain.v_loop_filter_chroma_intra,
                                  kind == 6 ? plain.h_loop_filter_luma_intra : plain.h_loop_filter_chroma_intra };
            const Intra simd[] = { kind == 6 ? fast.v_loop_filter_luma_intra : fast.v_loop_filter_chroma_intra,
                                   kind == 6 ? fast.h_loop_filter_luma_intra : fast.h_loop_filter_chroma_intra };
            if (ref[0] == simd[0] || ref[1] == simd[1]) return failed(kind, -1, 0, 0, 0, 0, 0, 0);
            /* Strict thresholds, opposite choices on the two sides and alternating active lanes. */
            static const uint8_t lines[][8] = {
                { 0, 243, 254, 250, 245, 251, 253, 255 }, { 255, 253, 251, 245, 250, 254, 243, 0 },
                { 0, 119, 120, 120, 126, 126, 127, 255 }, { 255, 119, 120, 120, 136, 136, 136, 0 },
                { 1, 112, 112, 120, 121, 122, 123, 4 }, { 0, 120, 121, 120, 121, 129, 121, 0 },
                { 255, 0, 1, 2, 3, 4, 5, 255 }, { 0, 255, 254, 254, 253, 253, 255, 0 },
            };
            for (int n = 0; n < 4096; n++) for (int h = 0; h < 2; h++) {
                const int stride = 32 + n % 32, start = 5 * stride + 8 + n % 8;
                const int alpha = n % 4 ? between(0, 255) : 16, beta = n % 4 ? between(0, 255) : 8;
                for (int i = 0; i < bytes; i++)
                    a[i] = b[i] = n % 4 == 1 ? random32() : n % 4 == 2 ? 255 * (random32() & 1) : between(120, 135);
                if (!(n % 4)) for (int i = 0; i < (kind == 6 ? 16 : 8); i++) for (int j = 0; j < 8; j++) {
                    const int at = start + (h ? i * stride + j - 4 : (j - 4) * stride + i);
                    a[at] = b[at] = lines[(i + n / 4) % 8][j];
                }
                ref[h](a + start, stride, alpha, beta);
                simd[h](b + start, stride, alpha, beta);
                if (!same(a, b, bytes)) return failed(kind, n, stride, h, alpha, beta, 0, 0);
                count++;
            }
        } else if (kind == 3) {
            static const int offsets[] = { -128, -1, 0, 1, 127 };
            for (int d = 0; d <= 7; d++) for (int w = -128; w <= 128; w++) for (int k = 0; k <= 5; k++) {
                const int offset = k < 5 ? offsets[k] : between(-128, 127);
                const int height = 2 << (random32() & 3);
                for (int i = 0; i < bytes; i++) a[i] = b[i] = k == 0 || k == 4 ? 255 : random32();
                for (int i = 0; i < 2; i++) {
                    plain.weight_pixels_tab[i](a, 32, height, d, w, offset);
                    fast.weight_pixels_tab[i](b, 32, height, d, w, offset);
                    if (plain.weight_pixels_tab[i] == fast.weight_pixels_tab[i] || !same(a, b, bytes))
                        return failed(kind, d, w, offset, height, i, 0, 0);
                    count++;
                }
            }
        } else {
            static const int edges[] = { -128, -64, -1, 0, 1, 32, 64, 127, 128 };
            static const int offsets[] = { -256, -255, -2, -1, 0, 1, 253, 254 };
            for (int n = 0; n < 16384; n++) {
                const int stride = n & 1 ? 48 : 32, height = 2 << (n >> 1 & 3);
                const int shift = n < 4096 ? 5 : between(0, 7);
                const int d = n < 4096 ? between(-64, 128) : n < 8192 ? edges[n % 9] : between(-128, 128);
                const int s = n < 4096 ? 64 - d : n < 8192 ? edges[n / 9 % 9] : between(-128, 128);
                const int offset = n < 4096 ? 0 : n < 8192 ? offsets[n % 8] : between(-256, 254);
                for (int i = 0; i < bytes; i++) {
                    source[i] = n & 8 ? random32() : 255 * (random32() & 1);
                    a[i] = b[i] = n & 8 ? random32() : 255 * (random32() & 1);
                }
                for (int i = 0; i < 2; i++) {
                    plain.biweight_pixels_tab[i](a, source, stride, height, shift, d, s, offset);
                    fast.biweight_pixels_tab[i](b, source, stride, height, shift, d, s, offset);
                    if (plain.biweight_pixels_tab[i] == fast.biweight_pixels_tab[i] || !same(a, b, bytes))
                        return failed(kind, n, shift, d, s, offset, height, i);
                    count++;
                }
            }
        }
    }
    return count;
}

#define CADENCE_TEST_BINS
#include "../../decoder/avc-bin.c"

/* Compare the output bit, state, normalized range, refill and consumed
 * bytes on both sides of every arithmetic interval boundary. */
EXPORT("avc_bins")
int avc_bins(int seed) {
    int count = 0;
    state = seed * 2654435761u + 1;
    for (int range = 256; range <= 510; range++) for (int s = 0; s < 128; s++) {
        const int edge = range - ff_h264_lps_range[2 * (range & 0xc0) + s];
        for (int n = 0; n < CABAC_BITS; n++) for (int i = 0; i < 5; i++) {
            const int high = i == 0 ? 0 : i == 1 ? edge - 1 : i == 2 ? edge : i == 3 ? range - 1 : between(0, range - 1);
            const int lo = i == 0 || i == 2 ? 0 : i == 1 || i == 3 ? CABAC_MASK * 2 : random32() & (CABAC_MASK * 2);
            const int low = (high << (CABAC_BITS + 1)) | ((lo & -(2 << n)) | (1 << n));
            a[0] = random32();
            a[1] = random32();
            CABACContext p = { .range = range, .low = low, .bytestream = a, .bytestream_end = a + 2 }, q = p;
            uint8_t x = s, y = s;
            if (get_cabac(&p, &x) != avc_bin(&q, &y) || p.low != q.low || p.range != q.range ||
                p.bytestream != q.bytestream || x != y)
                return failed(6, range, s, n, i, low, x, y);
            count++;
        }
    }
    return count;
}

#include "../../decoder/boundaries.c"

/* Compare the entire strength maps, including stale entries outside each write. */
EXPORT("boundaries")
int boundaries(int seed) {
    enum { SIDE = 32, STRONG = SIDE + 1 };
    static HEVCContext stream;
    static HEVCLocalContext lc;
    static HEVCSPS sps;
    static HEVCPPS pps;
    static HEVCFrame frame;
    static RefPicListTab lists[2];
    static RefPicListTab *refs[] = { lists, lists + 1, lists, lists + 1 };
    static int order[] = { 0, 1, 2, 3 };
    static MvField fields[SIDE * SIDE];
    static uint8_t cbf[SIDE * SIDE], h[2][STRONG * STRONG], v[2][STRONG * STRONG];
    HEVCLayerContext *layer = &stream.layers[0];
    lc.parent = &stream, stream.cur_frame = &frame, frame.pps = &pps, pps.sps = &sps;
    sps.log2_ctb_size = 6, sps.ctb_width = 2, pps.ctb_addr_rs_to_ts = order;
    frame.tab_mvf = fields, frame.refPicList = lists[0].refPicList, frame.rpl_tab = refs;
    layer->bs_width = STRONG, layer->cbf_luma = cbf;
    state = seed * 2654435761u + 1;
    for (int test = 0; test < 8192; test++) {
        const int kind = test % 32;
        const int log2_size = test == 25 ? 2 : kind == 28 ? 5 : between(2, 6);
        const int size = 1 << log2_size;
        const int edge = kind >= 19 && kind < 25;
        const int x = test == 25 ? 4 : edge ? 64 : size * between(0, 128 / size - 1);
        const int y = test == 25 ? 4 : edge ? 64 : size * between(0, 128 / size - 1);
        lc.cu.pred_mode = edge ? (kind - 19) % 3 : kind < 4 ? MODE_INTRA : kind < 9 ? MODE_SKIP : MODE_INTER;
        lc.cu.part_mode = kind >= 12 && kind < 19 ? kind - 11 : PART_2Nx2N;
        lc.boundary_flags = edge ? between(1, 15) : 0;
        stream.sh.slice_loop_filter_across_slices_enabled_flag = between(0, 1);
        pps.loop_filter_across_tiles_enabled_flag = between(0, 1);
        lc.tile_bs_defer = between(0, 1);
        sps.log2_min_pu_size = kind == 25 || kind == 27 ? 3 : 2;
        sps.log2_min_tb_size = kind == 26 || kind == 27 ? 3 : 2;
        const int width = sps.min_pu_width = 128 >> sps.log2_min_pu_size;
        sps.min_tb_width = 128 >> sps.log2_min_tb_size;
        /* A 4x4 transform starting at (4, 4) still belongs to the first 8x8 prediction unit. */
        const int col = x >> sps.log2_min_pu_size, row = y >> sps.log2_min_pu_size;
        const int start = row * width + col, n = FFMAX(1, size >> sps.log2_min_pu_size);
        const int flag = lc.cu.pred_mode == MODE_INTRA || kind == 28 ? PF_INTRA : between(PF_L0, PF_BI);
        MvField here = { .mv = { { -3, 7 }, { 6, -2 } }, .ref_idx = { 0, 1 }, .pred_flag = flag };
        for (int list = 0; list < 2; list++) for (int ref = 0; ref < 2; ref++)
            for (int i = 0; i < 4; i++) lists[list].refPicList[ref].list[i] = between(0, 2);
        for (int i = 0; i < n; i++) {
            MvField other = here;
            if (between(0, 2)) {
                other.pred_flag = between(PF_INTRA, PF_BI);
                const int list = between(0, 1);
                other.ref_idx[list] = between(0, 3);
                if (between(0, 1)) other.mv[list].x += between(-4, 4);
                else other.mv[list].y += between(-4, 4);
            }
            if (col) fields[start + width * i - 1] = other;
            if (row) fields[start - width + i] = other;
            if (lc.cu.part_mode != PART_2Nx2N && i == n / 2)
                here.mv[0].x += 100, here.mv[1].y += 100;
            for (int j = 0; j < n; j++) fields[start + width * i + j] = here;
        }
        for (int i = 0; i < sizeof(cbf); i++) cbf[i] = !(random32() & 3);
        memset(h, 0xcc, sizeof(h));
        memset(v, 0xdd, sizeof(v));
        for (int i = 0; i < 2; i++) {
            layer->horizontal_bs = h[i], layer->vertical_bs = v[i];
            (i ? ff_hevc_deblocking_boundary_strengths : plain_boundaries)(&lc, layer, &pps, x, y, log2_size);
        }
        if (!same(h[0], h[1], sizeof(h[0])) || !same(v[0], v[1], sizeof(v[0])))
            return failed(7, test, size, x, y, flag, lc.cu.part_mode, lc.boundary_flags);
    }
    return 8192;
}

#include "../../decoder/paired.h"

/* Compare entire grids, including padding between rows and both
 * ends of a partition. Uneven widths stay on the FFmpeg path. */
EXPORT("prediction_grids")
int prediction_grids(int seed) {
    enum { STRIDE_MV = 21, ROWS_MV = 18 };
    static MvField expected[STRIDE_MV * ROWS_MV], actual[STRIDE_MV * ROWS_MV];
    state = seed * 2654435761u + 1;
    int count = 0;
    for (int offset = 0; offset < 4; offset++) for (int width = 1; width <= 16; width++)
        for (int height = 1; height <= 16; height++) {
            MvField mv;
            for (int i = 0; i < sizeof(mv); i++) ((uint8_t *)&mv)[i] = random32();
            const int start = STRIDE_MV + offset;
            memset(actual, 0xa5, sizeof(actual));
            memset(expected, 0xa5, sizeof(expected));
            int used = set_prediction_motion(actual + start, STRIDE_MV, width, height, &mv);
            if (used != !(width & 3)) return failed(63, width, height, offset, used, 0, 0, 0);
            if (used) for (int j = 0; j < height; j++)
                for (int i = 0; i < width; i++)
                    memcpy(expected + start + j * STRIDE_MV + i, &mv, sizeof(mv));
            if (!same(actual, expected, sizeof(actual))) return failed(64, width, height, offset, used, 0, 0, 0);
            count++;
        }
    for (int offset = 0; offset < 16; offset++) for (int width = 0; width <= 32; width++) {
        const int value = between(-12, 255);
        memset(a, 0x5a, 64);
        memset(b, 0x5a, 64);
        memset(a + offset, value, width);
        set_prediction_row(b + offset, value, width);
        if (!same(a, b, 64)) return failed(65, width, value, offset, 0, 0, 0, 0);
        count++;
    }
    return count;
}

/* Compare whole-sample pairs with both FFmpeg calls, including the
 * bytes between output rows. The two references may be the same. */
EXPORT("paired")
int paired(int bits, int seed) {
    static const int sizes[] = { 3, 5, 6, 7, 8, 9 };
    const int z = SIZE(bits), max = (1 << bits) - 1;
    state = seed * 2654435761u + 1;
    ff_hevc_dsp_init(&plain, bits);
    memset(a, 0x5a, sizeof a), memset(b, 0x5a, sizeof b);
    const uint8_t *src = source + STRIDE, *ref = source + 4 * STRIDE;
    for (int i = 0; i < 2; i++) {
        const int short_row = i ? -STRIDE : 7 * z;
        if (average_pair(b + STRIDE, short_row, src, STRIDE, ref, STRIDE, 8, 2, bits) ||
            average_pair(b, STRIDE, src, short_row, ref, STRIDE, 8, 2, bits) ||
            average_pair(b, STRIDE, src, STRIDE, ref, short_row, 8, 2, bits) ||
            average_pair(b, STRIDE, src, STRIDE, ref, STRIDE, 8, 2, i ? 9 : 12) ||
            average_pair(b, STRIDE, src, STRIDE, ref, STRIDE, 8, i ? 65 : 0, bits) ||
            !same(a, b, sizeof a)) return failed(13, bits, i, 0, 0, 0, 0, 0);
        const int bad = i ? -1 : 16;
        SliceHeader sh = { .luma_log2_weight_denom = 8, .chroma_log2_weight_denom = i ? -1 : 8 };
        const MvField mv = { .ref_idx = { 0, 0 } };
        if (plain_pair(&sh, &mv, -1, 1, 0, 0, 0, 0) || plain_pair(&sh, &mv, 0, 1, 0, 0, 0, 0) ||
            plain_pair(&sh, &mv, i ? -2 : 2, 0, 0, 0, 0, 0)) return failed(14, bits, i, 0, 0, 0, 0, 0);
        sh.luma_log2_weight_denom = 0;
        for (int list = 0; list < 2; list++) {
            MvField invalid = mv;
            invalid.ref_idx[list] = bad;
            if (plain_pair(&sh, &invalid, -1, 1, 0, 0, 0, 0)) return failed(15, bits, list, bad, 0, 0, 0, 0);
        }
    }
    for (int i = 0; i < 10; i++) {
        const int w = widths[i];
        if ((w & 7) && (average_pair(b, STRIDE, source, STRIDE, source + STRIDE, STRIDE, w, 8, bits) ||
                        !same(a, b, sizeof a))) return failed(12, bits, w, 0, 0, 0, 0, 0);
    }
    for (int n = 0; n < 2048; n++) {
        const int i = sizes[n % 6], w = widths[i], h = 2 * between(1, 32);
        const int c = between(-1, 1), den = between(0, 7), unit = 1 << den;
        const int l = between(0, 15), r = between(0, 15), weighted = (n >> 1) & 1;
        const MvField mv = { .ref_idx = { l, r }, .pred_flag = PF_BI };
        SliceHeader sh = { .luma_log2_weight_denom = c < 0 ? den : (den + 1) & 7,
                           .chroma_log2_weight_denom = c < 0 ? (den + 1) & 7 : den };
        int16_t *w0 = c < 0 ? &sh.luma_weight_l0[l] : &sh.chroma_weight_l0[l][c];
        int16_t *w1 = c < 0 ? &sh.luma_weight_l1[r] : &sh.chroma_weight_l1[r][c];
        int16_t *o0 = c < 0 ? &sh.luma_offset_l0[l] : &sh.chroma_offset_l0[l][c];
        int16_t *o1 = c < 0 ? &sh.luma_offset_l1[r] : &sh.chroma_offset_l1[r][c];
        *w0 = *w1 = unit, *o0 = between(-127, 127), *o1 = -*o0;
        if (!plain_pair(&sh, &mv, c, weighted, 0, 0, 0, 0)) return failed(8, n, bits, c, den, l, r, 0);
        for (int k = 0; k < 4; k++)
            if (plain_pair(&sh, &mv, c, weighted, k == 0, k == 1, k == 2, k == 3)) return failed(8, n, bits, c, den, l, r, k + 1);
        int16_t *terms[] = { w0, w1, o0, o1 };
        for (int k = 0; k < 4; k++) {
            (*terms[k])++;
            if (plain_pair(&sh, &mv, c, 1, 0, 0, 0, 0) || !plain_pair(&sh, &mv, c, 0, 0, 0, 0, 0))
                return failed(8, n, bits, c, den, l, r, k + 5);
            (*terms[k])--;
        }
        const int ds = z * (w + between(0, 13)), as = z * (w + between(0, 11)), bs = z * (w + between(0, 9));
        const int d = z * between(1, 8);
        uint8_t *p = source + z * between(0, 7), *q = source + sizeof(source) / 2 + z * between(0, 7);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            sample(p + y * as, x, n % 5 ? random32() & max : (x & 1) * max, bits);
            sample(q + y * bs, x, n % 5 ? random32() & max : (y & 1) * max, bits);
        }
        const uint8_t *second = n % 7 ? q : p;
        const int stride = n % 7 ? bs : as;
        memset(a, 0x5a, sizeof a), memset(b, 0x5a, sizeof b);
        (c < 0 ? plain.put_hevc_qpel : plain.put_hevc_epel)[i][0][0](other, p, as, h, 0, 0, w);
        if (weighted)
            (c < 0 ? plain.put_hevc_qpel_bi_w : plain.put_hevc_epel_bi_w)[i][0][0](
                a + d, ds, second, stride, other, h, den, unit, unit, 0, 0, 0, w);
        else
            (c < 0 ? plain.put_hevc_qpel_bi : plain.put_hevc_epel_bi)[i][0][0](a + d, ds, second, stride, other, h, 0, 0, w);
        if (!average_pair(b + d, ds, p, as, second, stride, w, h, bits) || !same(a, b, sizeof a))
            return failed(9, n, bits, w, h, as, stride, ds);
        if (average_pair(b + d + ds, ds, b + d, ds, q, bs, w, h, bits) ||
            average_pair(b + d, ds, p, as, b + d + ds, ds, w, h, bits) || !same(a, b, sizeof a))
            return failed(10, n, bits, w, h, as, stride, ds);
        if (bits == 10) {
            // Force either input to take the signed path. Keep independent
            // inputs so even a change to a reference during fallback is visible.
            uint8_t original[sizeof source];
            if (n & 1) sample(p, 0, 1024, bits);
            else sample(q + (h - 1) * bs, w - 1, 1024, bits);
            memcpy(original, source, sizeof source);
            if (average_pair(b + d, ds, p, as, q, bs, w, h, bits) || !same(source, original, sizeof source))
                return failed(11, n, bits, w, h, 0, 0, 0);
            const Put put = (c < 0 ? plain.put_hevc_qpel : plain.put_hevc_epel)[i][0][0];
            const Bi bi = (c < 0 ? plain.put_hevc_qpel_bi : plain.put_hevc_epel_bi)[i][0][0];
            put(other, original + (p - source), as, h, 0, 0, w);
            bi(a + d, ds, original + (q - source), bs, other, h, 0, 0, w);
            put(other, p, as, h, 0, 0, w);
            bi(b + d, ds, q, bs, other, h, 0, 0, w);
            if (!same(a, b, sizeof a)) return failed(16, n, bits, w, h, as, bs, ds);
        }
    }
    return 2048;
}

static void square_scalar(uint8_t *p, const uint8_t *u, const uint8_t *v, int c, int side, int ds,
                          int flag, int weighted, int den) {
    const int i = side == 64 ? 9 : side == 32 ? 7 : 5;
    if (flag == PF_BI) {
        (c ? plain.put_hevc_epel : plain.put_hevc_qpel)[i][0][0](other, u, ds, side, 0, 0, side);
        if (weighted)
            (c ? plain.put_hevc_epel_bi_w : plain.put_hevc_qpel_bi_w)[i][0][0](
                p, ds, v, ds, other, side, den, 1 << den, 1 << den, 0, 0, 0, side);
        else
            (c ? plain.put_hevc_epel_bi : plain.put_hevc_qpel_bi)[i][0][0](p, ds, v, ds, other, side, 0, 0, side);
    } else if (weighted)
        (c ? plain.put_hevc_epel_uni_w : plain.put_hevc_qpel_uni_w)[i][0][0](
            p, ds, flag == PF_L1 ? v : u, ds, side, den, 1 << den, 0, 0, 0, side);
    else
        (c ? plain.put_hevc_epel_uni : plain.put_hevc_qpel_uni)[i][0][0](
            p, ds, flag == PF_L1 ? v : u, ds, side, 0, 0, side);
}

/* Exercise L0, L1 and both at each depth, comparing all three
 * planes with FFmpeg's scalar predictors, including unused bytes. */
EXPORT("hevc_squares")
int hevc_squares(int bits, int seed) {
    enum { W = 84, H = 76, N = 3 * W * H + 64 };
    static HEVCContext s;
    static HEVCSPS sps;
    static HEVCPPS pps;
    AVFrame f[3] = {0};
    RefPicList lists[2] = { { .nb_refs = 15 }, { .nb_refs = 15 } };
    HEVCFrame r[3] = { { .f = f }, { .f = f + 1 }, { .f = f + 2, .refPicList = lists } };
    const int z = SIZE(bits), bytes = W * H * z;
    _Alignas(16) uint8_t want[N], saved[2][N];
    state = seed * 2654435761u + 1;
    ff_hevc_dsp_init(&plain, bits);
    s.cur_frame = r + 2;
    sps.width = W, sps.height = H, sps.chroma_format_idc = 1;
    sps.pixel_shift = bits == 10, sps.bit_depth = sps.bit_depth_chroma = bits;
    for (int j = 1; j < 3; j++) sps.hshift[j] = sps.vshift[j] = 1;
    for (int j = 0; j < 3; j++) {
        f[j].buf[0] = av_buffer_alloc(N);
        if (!f[j].buf[0]) return -1;
        f[j].data[0] = f[j].buf[0]->data;
        f[j].data[1] = f[j].data[0] + bytes;
        f[j].data[2] = f[j].data[1] + bytes / 4;
        f[j].width = W, f[j].height = H;
        f[j].format = bits == 10 ? AV_PIX_FMT_YUV420P10LE : AV_PIX_FMT_YUV420P;
        f[j].linesize[0] = W * z;
        f[j].linesize[1] = f[j].linesize[2] = W * z / 2;
    }
    int count = 0;
    for (int t = 0; t < 1024; t++) {
        const int n = t & 1 ? 32 : 64, flag = PF_L0 + t / 2 % 3, weighted = t / 6 % 2;
        const int x = t & 16 ? W - n : 2 * between(0, (W - n) / 2);
        const int y = t & 32 ? H - n : 2 * between(0, (H - n) / 2);
        const int l = between(0, 14), h = between(0, 14);
        MvField mv = { .pred_flag = flag, .ref_idx = {flag & PF_L0 ? l : -1, flag & PF_L1 ? h : -1} };
        s.sh = (SliceHeader){ .slice_type = flag == PF_L0 && (t & 16) ? HEVC_SLICE_P : HEVC_SLICE_B,
                              .nb_refs = {15, 15}, .luma_log2_weight_denom = between(0, 7),
                              .chroma_log2_weight_denom = between(0, 7) };
        pps.weighted_pred_flag = s.sh.slice_type == HEVC_SLICE_P && weighted;
        pps.weighted_bipred_flag = s.sh.slice_type == HEVC_SLICE_B && weighted;
        int px[2], py[2];
        for (int k = 0; k < 2; k++) {
            px[k] = t & 64 ? (k ? W - n : 0) : 2 * between(0, (W - n) / 2);
            py[k] = t & 128 ? (k ? 0 : H - n) : 2 * between(0, (H - n) / 2);
            mv.mv[k] = (Mv){ 4 * (px[k] - x), 4 * (py[k] - y) };
            for (int i = 0; i < N / z; i++)
                sample(f[k].data[0], i, (t & 8) && (i % 7 == 0)
                    ? (1 << (bits - 2)) - !k : random32() & ((1 << bits) - 1), bits);
            memcpy(saved[k], f[k].data[0], N);
        }
        r[1].f = t % 13 ? f + 1 : f;
        uint8_t *dst[3];
        memset(f[2].data[0], 0x5a, N);
        memset(want, 0x5a, N);
        for (int c = 0; c < 3; c++) {
            const int div = c ? 2 : 1, side = n / div, ds = z * W / div;
            const int den = c ? s.sh.chroma_log2_weight_denom : s.sh.luma_log2_weight_denom;
            const int offset = flag == PF_BI ? between(-127, 127) : 0;
            if (weighted) {
                if (!c) {
                    s.sh.luma_weight_l0[l] = s.sh.luma_weight_l1[h] = 1 << den;
                    s.sh.luma_offset_l0[l] = offset, s.sh.luma_offset_l1[h] = -offset;
                } else {
                    s.sh.chroma_weight_l0[l][c - 1] = s.sh.chroma_weight_l1[h][c - 1] = 1 << den;
                    s.sh.chroma_offset_l0[l][c - 1] = offset, s.sh.chroma_offset_l1[h][c - 1] = -offset;
                }
            }
            dst[c] = f[2].data[c] + (y * ds + x * z) / div;
            uint8_t *p = want + (dst[c] - f[2].data[0]);
            const uint8_t *u = f[0].data[c] + (py[0] * ds + px[0] * z) / div;
            const uint8_t *v = r[1].f->data[c] + (py[1] * ds + px[1] * z) / div;
            square_scalar(p, u, v, c, side, ds, flag, weighted, den);
        }
        const HEVCFrame *r0 = flag & PF_L0 ? r : NULL, *r1 = flag & PF_L1 ? r + 1 : NULL;
        if (!whole_prediction(&s, &pps, &sps, &mv, r0, r1, x, y, n, dst[0], dst[1], dst[2]) ||
            !same(want, f[2].data[0], N) || !same(saved[0], f[0].data[0], N) || !same(saved[1], f[1].data[0], N))
            return failed(80, t, flag, weighted, n, x, y, bits);
        count++;
        if (bits == 10) {
            const int k = flag == PF_BI ? (t >> 4) & 1 : flag == PF_L1;
            const int c = t / 5 % 3, div = c ? 2 : 1;
            uint8_t *p = r[k].f->data[c] + ((py[k] + n - div) / div) * f[k].linesize[c];
            sample(p, (px[k] + n - div) / div, t & 2 ? 1024 : 4096, bits);
            memcpy(saved[r[k].f - f], r[k].f->data[0], N);
            memset(f[2].data[0], 0x5a, N);
            if (whole_prediction(&s, &pps, &sps, &mv, r0, r1, x, y, n, dst[0], dst[1], dst[2]) ||
                !same(saved[0], f[0].data[0], N) || !same(saved[1], f[1].data[0], N))
                return failed(81, t, k, c, n, x, y, bits);
            /* Compare ordinary prediction over the tentative stores with
             * prediction from the saved references into clean storage. */
            memset(want, 0x5a, N);
            for (int j = 0; j < 3; j++) {
                const int scale = j ? 2 : 1, ds = W * z / scale;
                const int den = j ? s.sh.chroma_log2_weight_denom : s.sh.luma_log2_weight_denom;
                const int u = f[0].data[j] - f[0].data[0] + (py[0] * ds + px[0] * z) / scale;
                const int v = f[1].data[j] - f[1].data[0] + (py[1] * ds + px[1] * z) / scale;
                square_scalar(want + (dst[j] - f[2].data[0]), saved[0] + u, saved[r[1].f - f] + v,
                              j, n / scale, ds, flag, weighted, den);
                square_scalar(dst[j], f[0].data[0] + u, r[1].f->data[0] + v, j, n / scale, ds, flag, weighted, den);
            }
            if (!same(want, f[2].data[0], N)) return failed(83, t, k, c, n, x, y, bits);
            count++;
        }
    }
    /* Each invalid prediction must fall back before a store. A
     * ten-bit sample discovered in a vector above is the exception. */
    memset(f[0].data[0], 0, N);
    memset(f[1].data[0], 1, N);
    for (int t = 0; t < 53; t++) {
        AVFrame ref = f[1], dst = f[2];
        AVBufferRef buf = *ref.buf[0];
        ref.buf[0] = &buf;
        r[1].f = &ref, r[2].f = &dst;
        MvField mv = { .pred_flag = t < 35 ? PF_BI : t >= 41 && t < 47 ? PF_L1 : PF_L0 };
        s.sh = (SliceHeader){ .slice_type = t >= 35 && t < 41 ? HEVC_SLICE_P : HEVC_SLICE_B, .nb_refs = {1,1},
                              .luma_weight_l0 = {1}, .luma_weight_l1 = {1},
                              .chroma_weight_l0 = {{1,1}}, .chroma_weight_l1 = {{1,1}} };
        pps.weighted_pred_flag = s.sh.slice_type == HEVC_SLICE_P;
        pps.weighted_bipred_flag = s.sh.slice_type == HEVC_SLICE_B;
        lists[1].nb_refs = 1;
        int x = 0, y = 0;
        if (t < 8) {
            x = y = 8;
            const int k = (t / 2) % 2, v = t < 4 ? 4 : 1;
            if (t & 1) mv.mv[k].x = -v;
            else mv.mv[k].y = v;
        } else if (t < 12) {
            const int v = t < 10 ? -8 : (t & 1 ? W : H) * 4;
            if (t & 1) mv.mv[1].x = v;
            else mv.mv[1].y = v;
        } else if (t < 15) ref.linesize[t - 12]++;
        else if (t < 18) dst.linesize[t - 15]++;
        else if (t == 18) ref = dst;
        else if (t == 19) {
            ref = dst;
            buf.data = ref.data[0], ref.buf[0] = &buf;
        } else if (t == 20) buf.size = bytes + bytes / 2 - 1;
        else if (t == 21) ref.data[2] += z;
        else if (t == 22) ref.buf[1] = &buf;
        else if (t == 23) ref.format = AV_PIX_FMT_YUV444P;
        else if (t == 24) ref.width--;
        else if (t == 25) x = 1;
        else if (t == 26) y = H - 30;
        else if (t == 27) mv.ref_idx[1] = -1;
        else if (t == 28) s.sh.nb_refs[1] = 0;
        else if (t == 29) lists[1].nb_refs = 0;
        else if (t == 30) s.sh.chroma_offset_l1[0][1]++;
        else if (t == 31) s.sh.chroma_weight_l0[0][0]++;
        else if (t == 32) s.sh.luma_weight_l1[0]++;
        else if (t == 33) s.sh.slice_type = HEVC_SLICE_P;
        else if (t == 34) s.sh.chroma_log2_weight_denom = -1;
        else {
            int16_t *terms[] = { &s.sh.luma_weight_l0[0], &s.sh.luma_offset_l0[0], &s.sh.chroma_weight_l0[0][0],
                &s.sh.chroma_offset_l0[0][0], &s.sh.chroma_weight_l0[0][1], &s.sh.chroma_offset_l0[0][1],
                &s.sh.luma_weight_l1[0], &s.sh.luma_offset_l1[0], &s.sh.chroma_weight_l1[0][0],
                &s.sh.chroma_offset_l1[0][0], &s.sh.chroma_weight_l1[0][1], &s.sh.chroma_offset_l1[0][1] };
            (*terms[(t - 35) % 12])++;
        }
        memset(dst.data[0], 0x5a, N);
        memset(want, 0x5a, N);
        const HEVCFrame *r0 = mv.pred_flag & PF_L0 ? r : NULL, *r1 = mv.pred_flag & PF_L1 ? r + 1 : NULL;
        const int yp = t < 8 ? z * (8 * W + 8) : 0, uv = t < 8 ? z * (2 * W + 4) : 0;
        if (whole_prediction(&s, &pps, &sps, &mv, r0, r1, x, y, 32, dst.data[0] + yp,
                             dst.data[1] + uv, dst.data[2] + uv) || !same(want, dst.data[0], N))
            return failed(82, t, bits, seed, 0, 0, 0, 0);
        if ((t >= 30 && t <= 32) || t >= 35) {
            /* Only the other slice type enables its weights. */
            pps.weighted_pred_flag ^= 1;
            pps.weighted_bipred_flag ^= 1;
            for (int c = 0; c < 3; c++)
                square_scalar(want + (dst.data[c] - dst.data[0]), f[0].data[c], ref.data[c], c, c ? 16 : 32,
                              dst.linesize[c], mv.pred_flag, 0, 0);
            if (!whole_prediction(&s, &pps, &sps, &mv, r0, r1, x, y, 32, dst.data[0], dst.data[1], dst.data[2]) ||
                !same(want, dst.data[0], N)) return failed(84, t, bits, seed, 0, 0, 0, 0);
            count++;
        }
    }
    for (int i = 0; i < 3; i++) av_buffer_unref(&f[i].buf[0]);
    return count;
}

#include "../../decoder/whole.h"

/* Whole progressive macroblocks, including the last sample of each plane.
 * Compare the prediction with signed scalar weights and preserve all padding. */
EXPORT("macroblocks")
int macroblocks(int seed) {
    enum { N = 8448 };
    static const uint8_t limits[][2] = {
        {0,255}, {255,0}, {0,0}, {255,255}, {128,127}, {127,128}, {0,127}, {0,128}, {128,192}, {192,128},
    };
    static H264Context h;
    static H264SliceContext sl;
    static H264Picture sources[2];
    static AVFrame frames[3];
    static SPS sps;
    static uint8_t want[N];
    state = seed * 2654435761u + 1;
    h.ps.sps = &sps, sps.chroma_format_idc = 1;
    h.mb_width = h.mb_height = 4;
    h.cur_pic.f = frames + 2;
    for (int i = 0; i < 3; i++) {
        if (!frames[i].buf[0]) frames[i].buf[0] = av_buffer_alloc(N);
        if (!frames[i].buf[0]) return -1;
    }
    int count = 0;
    /* Exercise all 193 implicit weights on the byte limits too,
     * including (-64, 128) and its reverse. */
    for (int t = 0; t < 4096 + 4 * 193; t++) {
        const int limits_only = t >= 4096;
        const int stride = sl.mb_linesize = 64 + between(0, 15);
        const int chroma = sl.mb_uvlinesize = 32 + between(0, 15);
        const int pos[] = { between(0, 7), 5168 + between(0, 7), 6816 + between(0, 7) };
        const int l0 = t % 4 != 1, l1 = t % 4 != 0, weighted = t % 4 == 3;
        const int weight = weighted ? (t / 4) % 193 - 64 : l0 && l1 ? 32 : l0 ? 64 : 0;
        const int x = sl.mb_x = between(0, 3), y = sl.mb_y = between(0, 3);
        const int i0 = between(0, 15), i1 = between(0, 15);
        sl.pwt.use_weight = weighted || limits_only ? 2 : 0;
        sl.pwt.implicit_weight[i0][i1][y & 1] = l0 && l1 ? weight : -64;
        sl.pwt.implicit_weight[i0][i1][!(y & 1)] = 32;
        int px[2], py[2];
        for (int k = 0; k < 2; k++) {
            const int index = sl.ref_cache[k][scan8[0]] = k ? i1 : i0;
            H264Ref *r = &sl.ref_list[k][index];
            r->reference = PICT_FRAME | ((t >> (k + 2)) & 1 ? DELAYED_PIC_REF : 0);
            r->parent = &sources[k], sources[k].f = &frames[k];
            px[k] = t & 8 ? (t & 16 ? 24 : 0) : between(0, 24);
            py[k] = t & 8 ? (t & 32 ? 24 : 0) : between(0, 24);
            sl.mv_cache[k][scan8[0]][0] = (px[k] - x * 8) * 8;
            sl.mv_cache[k][scan8[0]][1] = (py[k] - y * 8) * 8;
            for (int p = 0; p < 3; p++) {
                r->data[p] = frames[k].data[p] = frames[k].buf[0]->data + pos[p];
                r->linesize[p] = p ? chroma : stride;
            }
            for (int j = 0; j < N; j++) frames[k].buf[0]->data[j] = random32() >> 9;
        }
        if (!l0) sl.ref_cache[0][scan8[0]] = -1;
        if (!l1) sl.ref_cache[1][scan8[0]] = -1;
        uint8_t *out = h.cur_pic.f->buf[0]->data, *dst[3];
        memset(out, 0x5a, N);
        memset(want, 0x5a, N);
        for (int p = 0; p < 3; p++) {
            const int w = p ? 8 : 16, step = p ? chroma : stride, off = pos[p] + w * (x + y * step);
            uint8_t *u = frames[0].data[p] + (px[0] + py[0] * step) * (p ? 1 : 2);
            uint8_t *v = frames[1].data[p] + (px[1] + py[1] * step) * (p ? 1 : 2);
            dst[p] = out + off;
            for (int row = 0; row < w; row++) for (int col = 0; col < w; col++) {
                const int j = row * step + col;
                if (limits_only) {
                    const uint8_t *pair = limits[(row * w + col) % FF_ARRAY_ELEMS(limits)];
                    u[j] = pair[0], v[j] = pair[1];
                }
                want[off + j] = av_clip_uint8((u[j] * weight + v[j] * (64 - weight) + 32) >> 6);
            }
        }
        if (!whole_mb(&h, &sl, l0, l1, dst[0], dst[1], dst[2]) || !same(out, want, N))
            return failed(60, t, weight, x, y, stride, chroma, seed);
        count++;
    }
    /* Refusals must precede even the first destination store. Start
     * each one at an otherwise legal two-reference prediction. */
    AVFrame shared = {0};
    H264Picture alias = { .f = &shared };
    shared.buf[0] = av_buffer_ref(frames[2].buf[0]);
    if (!shared.buf[0]) return -1;
    for (int guard = 0; guard < 25; guard++) {
        sl.mb_x = sl.mb_y = 1;
        sl.mb_field_decoding_flag = guard == 0;
        sl.pwt.use_weight = guard == 1 ? 1 : 2;
        sl.pwt.implicit_weight[0][0][1] = guard == 2 ? -65 : guard == 3 ? 129 : 32;
        sps.chroma_format_idc = guard == 4 ? 2 : 1;
        for (int k = 0; k < 2; k++) {
            sl.ref_cache[k][scan8[0]] = 0;
            sl.mv_cache[k][scan8[0]][0] = sl.mv_cache[k][scan8[0]][1] = 0;
            H264Ref *r = &sl.ref_list[k][0];
            r->reference = PICT_FRAME;
            r->parent = &sources[k];
            for (int p = 0; p < 3; p++) {
                r->data[p] = frames[k].data[p];
                r->linesize[p] = p ? sl.mb_uvlinesize : sl.mb_linesize;
            }
        }
        H264Ref *r = &sl.ref_list[1][0];
        if (guard >= 5 && guard <= 8) sl.mv_cache[(guard - 5) / 2][scan8[0]][(guard - 5) % 2] = guard < 7 ? 1 : 4;
        if (guard >= 9 && guard <= 12) sl.mv_cache[1][scan8[0]][(guard - 9) % 2] = guard < 11 ? -72 : 136;
        if (guard == 13) sl.ref_cache[0][scan8[0]] = 16;
        if (guard == 14) sl.ref_cache[1][scan8[0]] = -1;
        if (guard == 15) r->reference = PICT_BOTTOM_FIELD;
        if (guard == 16) {
            r->parent = &alias;
            r->data[0] = shared.buf[0]->data;
            r->data[1] = r->data[0] + 5168;
            r->data[2] = r->data[0] + 6816;
        }
        if (guard >= 17 && guard < 20) r->linesize[guard - 17]++;
        if (guard == 20) r->reference = PICT_TOP_FIELD | DELAYED_PIC_REF;
        if (guard == 21) r->reference = DELAYED_PIC_REF;
        if (guard == 22) r->parent = NULL;
        if (guard == 23) sps.chroma_format_idc = 0;
        const int lists = guard != 24;
        uint8_t *out = frames[2].buf[0]->data;
        memset(out, 0x5a, N), memset(want, 0x5a, N);
        if (whole_mb(&h, &sl, lists, lists, out, out + 5168, out + 6816) || !same(out, want, N))
            return failed(61, guard, seed, 0, 0, 0, 0, 0);
    }
    av_buffer_unref(&shared.buf[0]);
    sl.mb_field_decoding_flag = 0;
    for (int i = 0; i < 3; i++) av_buffer_unref(&frames[i].buf[0]);
    return count;
}

#include "../../decoder/avc-edges.h"

/* A middle prediction with a complete filter neighbour on each side.
 * A coded chroma block or coefficients away from the seam do not
 * change the two luma edge strengths. */
EXPORT("avc_edges")
int avc_edges(int seed) {
    enum { at = 5, left = 4, top = 1, step = 12, base = 4 * step + 4 };
    static H264Context h;
    static H264SliceContext sl;
    static uint16_t slices[8], pattern[8];
    static uint32_t type[8];
    static uint8_t nnz[8][48];
    static int8_t qp[8], refs[2][32];
    static int16_t mv[2][96][2];
    state = seed * 2654435761u + 1;
    h.mb_stride = 4, h.b_stride = step;
    h.slice_table = slices, h.cbp_table = pattern, h.non_zero_count = nnz;
    h.cur_pic.mb_type = type, h.cur_pic.qscale_table = qp;
    sl.mb_xy = at, sl.qp_thresh = 12;
    int cases = 0;
    for (int pass = 0; pass < 32; pass++) {
        const int both = pass & 1;
        const int lists = both ? MB_TYPE_L0L1 : pass & 2 ? MB_TYPE_L1 : MB_TYPE_L0;
        const int pred = MB_TYPE_16x16 | lists | (pass & 4 ? MB_TYPE_SKIP : 0);
        for (int k = 0; k < 2; k++) {
            h.cur_pic.ref_index[k] = refs[k];
            /* Leave a row above the test field even if the top check is missing. */
            h.cur_pic.motion_val[k] = mv[k] + step;
            const int ref = pass & 8 ? 15 : between(0, 14);
            memset(refs[k], ref, sizeof refs[k]);
            const int16_t dx = random32(), dy = random32();
            for (int n = 0; n < 96; n++) mv[k][n][0] = dx, mv[k][n][1] = dy;
        }
        for (int guard = 0; guard < 57; guard++) {
            h.picture_structure = PICT_FRAME, h.mb_aff_frame = 0;
            sl.mb_field_decoding_flag = 0, sl.mb_x = sl.mb_y = 1;
            sl.list_count = lists == MB_TYPE_L0 && (pass & 16) ? 1 : 2;
            sl.slice_num = 7;
            int end = 3;
            for (int i = 0; i < 8; i++) slices[i] = 7, qp[i] = 13, type[i] = pred;
            pattern[at] = pass & 4 ? 0 : (pass & 8 ? 16 : 32);
            memset(nnz, 0, sizeof nnz);
            nnz[left][2] = nnz[top][11] = nnz[at][16] = 1;
            const int list = lists == MB_TYPE_L1 || (both && (pass & 16));
            const int ref = refs[list][at * 4];
            if (guard == 1) sl.mb_x = 0;
            if (guard == 2) sl.mb_y = 0;
            if (guard == 3) end = 2;
            if (guard == 4) h.mb_aff_frame = 1;
            if (guard == 5) sl.mb_field_decoding_flag = 1;
            if (guard == 6) h.picture_structure = PICT_TOP_FIELD;
            if (guard == 7) pattern[at] |= 8;
            if (guard >= 8 && guard <= 11) slices[(int[]){left,top,at,top+1}[guard - 8]]++;
            if (guard == 12) sl.slice_num = slices[left] = slices[top] = slices[at] = slices[top+1] = 0xffff;
            if (guard == 13) qp[at + 1] = sl.qp_thresh;
            if (guard == 14) type[at + 1] = MB_TYPE_INTRA4x4;
            if (guard == 15) type[at + 1] |= MB_TYPE_INTERLACED;
            if (guard == 16) type[top + 1] = 0;
            if (guard >= 17 && guard <= 19) type[(int[]){at,left,top}[guard - 17]] = MB_TYPE_16x8 | lists;
            if (guard == 20) type[left] |= MB_TYPE_INTERLACED;
            if (guard == 21) type[top] |= MB_TYPE_8x8DCT;
            if (guard == 22) type[left] ^= MB_TYPE_L1;
            if (guard == 23) type[top] ^= MB_TYPE_L0;
            if (guard == 24) sl.list_count = 0;
            if (guard == 25) sl.list_count = 3;
            if (guard >= 26 && guard < 42) nnz[at][guard - 26] = 1;
            if (guard >= 42 && guard < 46) nnz[left][4 * (guard - 42) + 3] = 1;
            if (guard >= 46 && guard < 50) nnz[top][12 + guard - 46] = 1;
            if (guard == 50) refs[list][4 * left + 1] ^= 1;
            if (guard == 51) refs[list][4 * top + 2] ^= 1;
            if (guard == 52) refs[list][4 * at] = refs[list][4 * left + 1] = refs[list][4 * top + 2] = -1;
            const int side = guard < 55 ? base - 1 : base - step;
            if (guard >= 53) mv[list][step + side][guard & 1] ^= 4;
            const int take = skip_avc_filter(&h, &sl, type[at], end);
            if (guard >= 53) mv[list][step + side][guard & 1] ^= 4;
            refs[list][4 * at] = refs[list][4 * left + 1] = refs[list][4 * top + 2] = ref;
            if (take != (guard == 0)) return failed(68, seed, pass, guard, list, pred, ref, take);
            cases++;
        }
    }
    return cases;
}

#include "../../decoder/rows.h"

EXPORT("edge_rows")
int edge_rows(int bits, int seed) {
    const int size = SIZE(bits);
    state = seed * 2654435761u + 1;
    for (int i = 0; i < sizeof source; i++) source[i] = random32();
    int count = 0;
    for (int n = 0; n <= 144; n++) for (int k = 0; k < 16; k++) {
        const uint8_t *p = source + k;
        const int d = 16 + ((k + seed) & 15);
        memset(a, 0x5a, STRIDE), memset(b, 0x5a, STRIDE);
        memcpy(a + d, p, n);
        copy_edge_row(b + d, p, n);
        if (!same(a, b, STRIDE)) return failed(bits, seed, n, k, d, 0, 0, 0);
        count++;
    }

    /* Pad the test plane so every requested origin lies in the allocation.
     * Compute the expected border one sample at a time. */
    VideoDSPContext dsp;
    ff_videodsp_init(&dsp, bits);
    for (int i = 0; i < 1024; i++) {
        const int w = 1 + random32() % 71, h = 1 + random32() % 71;
        const int width = 1 + random32() % 64, height = 1 + random32() % 32;
        const int x = (int)(random32() % 136) - 72, y = (int)(random32() % 64) - 32;
        const int ss = i & 1 ? STRIDE : -STRIDE, ds = i & 2 ? STRIDE : -STRIDE;
        const uint8_t *p = source + 48 * STRIDE + 80 * size;
        const int d = (ds > 0 ? 2 : ROWS_MAX - 3) * STRIDE + (i & 7) * size;
        memset(a, 0x5a, sizeof a), memset(b, 0x5a, sizeof b);
        for (int row = 0; row < h; row++) for (int col = 0; col < w; col++) {
            const int sy = av_clip(y + row, 0, height - 1), sx = av_clip(x + col, 0, width - 1);
            memcpy(a + d + row * ds + col * size, p + sy * ss + sx * size, size);
        }
        dsp.emulated_edge_mc(b + d, p + y * ss + x * size, ds, ss, w, h, x, y, width, height);
        if (!same(a, b, sizeof a)) return failed(bits, i, w, h, x, y, width, height);
        count++;
    }
    return count;
}
