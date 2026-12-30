/* SPDX-License-Identifier: LGPL-2.1-or-later */
#include "libavcodec/h264_slice.c.in"
#include "../../decoder/avc-edges.h"

/* Run the generated loop beside FFmpeg's original and record the
 * columns that actually skip filling the filter caches. */
static unsigned skipped_columns;
static int count_skip(const H264Context *h, const H264SliceContext *sl, int type, int end) {
    if (!skip_avc_filter(h, sl, type, end)) return 0;
    skipped_columns |= 1u << sl->mb_x;
    return 1;
}
#define loop_filter measured_row
#define skip_avc_filter count_skip
#include "filter-row.inc"
#undef skip_avc_filter
#undef loop_filter

__attribute__((export_name("avc_rows")))
int avc_rows(void) {
    enum { W = 8, H = 3, S = W + 1, B = 4 * W, N = H * S, M = H * 4 * B,
           Y = W * H * 256, P = Y + Y / 2 };
    static H264Context h;
    static H264SliceContext sl, original;
    static SPS sps;
    static PPS pps;
    static AVFrame f;
    static uint8_t border[W][96], saved[W][96], nnz[N][48];
    static _Alignas(16) uint8_t pixels[P], input[P], expected[P];
    static int8_t qp[N], refs[2][N * 4];
    static int16_t mv[2][M][2];
    static uint32_t type[N], map[N];
    static uint16_t slices[N], cbp[N];
    h.ps.sps = &sps, h.ps.pps = &pps;
    h.mb_stride = S, h.mb_width = W, h.mb_height = H, h.b_stride = B;
    h.picture_structure = PICT_FRAME, h.chroma_y_shift = h.chroma_x_shift = 1;
    h.cur_pic.f = &f, h.cur_pic.mb_type = type, h.cur_pic.qscale_table = qp;
    h.non_zero_count = nnz, h.mb2b_xy = map, h.cbp_table = cbp, h.slice_table = slices;
    sps.chroma_format_idc = 1, sps.bit_depth_luma = sps.bit_depth_chroma = 8;
    ff_h264dsp_init(&h.h264dsp, 8, 1);
    for (int k = 0; k < 2; k++) {
        h.cur_pic.ref_index[k] = refs[k], h.cur_pic.motion_val[k] = mv[k];
        for (int i = 0; i < 16; i++) h.ref2frm[7][k][i + 2] = 16 * k + i;
        for (int i = 0; i < 52; i++) pps.chroma_qp_table[k][i] = i;
    }
    for (int i = 0; i < N; i++) map[i] = 4 * (i % S + (i / S) * B);
    f.data[0] = pixels, f.data[1] = pixels + Y, f.data[2] = pixels + Y + Y / 4;
    for (int c = 0; c < 3; c++) {
        const int side = c ? 8 : 16;
        uint8_t *p = input + (f.data[c] - pixels);
        for (int y = 0; y < H * side; y++)
            for (int x = 0; x < W * side; x++) p[y * W * side + x] = 41 + 50 * c + (x / side + y / side) * 6;
    }
    for (int t = 0; t < 192; t++) {
        const int mode = t % 4, lists = (t / 4) % 4, end = 6 + t / 64, last = S + end - 1;
        const int flags = lists < 2 ? MB_TYPE_L0 : lists == 2 ? MB_TYPE_L1 : MB_TYPE_L0L1;
        memset(&sl, 0, sizeof sl);
        sl.linesize = W * 16, sl.uvlinesize = W * 8, sl.top_borders[1] = border;
        sl.mb_y = 1, sl.qscale = 40, sl.qp_thresh = 15, sl.slice_num = 7;
        sl.list_count = lists ? 2 : 1, sl.deblocking_filter = 1 + ((t >> 4) & 1);
        pps.cabac = (t >> 5) & 1;
        memset(sl.mv_cache, 0x32, sizeof sl.mv_cache);
        memset(sl.ref_cache, 0x74, sizeof sl.ref_cache);
        memset(sl.non_zero_count_cache, 0x48, sizeof sl.non_zero_count_cache);
        memset(nnz, 0, sizeof nnz);
        for (int i = 0; i < N; i++) {
            type[i] = MB_TYPE_16x16 | flags;
            qp[i] = 40, slices[i] = 7, cbp[i] = 16 * (i % 3);
        }
        for (int k = 0; k < 2; k++) {
            memset(refs[k], (t + k) & 15, sizeof refs[k]);
            for (int i = 0; i < M; i++) mv[k][i][0] = t + k, mv[k][i][1] = -t;
        }
        /* An intra or low-quantizer successor can leave parts of
         * the previous cache untouched. Exercise both early exits. */
        if (mode == 1) cbp[last] |= 1, nnz[last][0] = 1;
        if (mode == 2) type[last] = MB_TYPE_INTRA4x4;
        if (mode == 3) qp[last] = qp[last - 1] = qp[last - S] = 15;
        memcpy(&original, &sl, sizeof sl);
        memcpy(pixels, input, P);
        memset(border, 0x5a, sizeof border);
        loop_filter(&h, &original, 1, end);
        memcpy(expected, pixels, P);
        memcpy(saved, border, sizeof saved);
        if (mode == 1 && !memcmp(input, expected, P)) return -1;
        memcpy(pixels, input, P);
        memset(border, 0x5a, sizeof border);
        skipped_columns = 0;
        measured_row(&h, &sl, 1, end);
        const int stop = end - 1 - (mode == 2) - 2 * (mode == 3);
        if (memcmp(&sl, &original, sizeof sl)) return -2;
        if (memcmp(pixels, expected, P)) return -3;
        if (memcmp(border, saved, sizeof saved)) return -4;
        if (skipped_columns != (1u << stop) - 2) return -5;
    }
    return 192;
}
