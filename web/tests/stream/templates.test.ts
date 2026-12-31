/// <reference types="node" />
import { spawnSync } from 'node:child_process'
import { resolve } from 'node:path'
import { expect, it } from 'vite-plus/test'

const rewrite = (name: string, input: string) => spawnSync('awk', ['-f', resolve(import.meta.dirname, '../../decoder', name + '.awk')], {
  input, encoding: 'utf8', timeout: 5000,
})

const copy = '        memcpy(buf, src, w * sizeof(pixel));\n'
const rows = '#include "bit_depth_template.c"\n' + copy.repeat(3)

const motionLoop = '    for (j = 0; j < nPbH >> sps->log2_min_pu_size; j++)'
const predict = `#include "hevcdec.h"
${motionLoop}
        memset(&l->tab_ipm[i], mode, n);
        memset(&l->tab_ipm[j], INTRA_DC, n);
        memset(&tab_ct_depth[i], depth, n);
        memset(&l->skip_flag[i], value, n);
        memset(&l->skip_flag[i], 0, n);
        memset(&l->qp_y_tab[i], qp, n);
    s->hevcdsp.put_hevc_qpel[0]();
    s->hevcdsp.put_hevc_epel[0]();
    if (current_mv.pred_flag == PF_L0) {
`

it('writes the HEVC motion field before a missing reference can return', () => {
  const assignment = `${motionLoop}
        for (i = 0; i < nPbW >> sps->log2_min_pu_size; i++)
            tab_mvf[(y_pu + j) * min_pu_width + x_pu + i] = current_mv;`
  const references = [0, 1].map(n => `    if (current_mv.pred_flag & PF_L${n}) {
        if (!ref${n} || !ref${n}->f) return;
        hevc_await_progress(s, ref${n}, &current_mv.mv[${n}], y0, nPbH);
    }`).join('\n')
  const result = rewrite('predict', predict.replace(motionLoop, assignment + '\n' + references))
  expect(result.status, result.stderr).toBe(0)
  const guarded = /if \(!set_prediction_motion\([^;{}]+&current_mv\)\)\s*$/
  const at = result.stdout.indexOf(assignment + '\n' + references)
  expect(at).toBeGreaterThan(0)
  expect(result.stdout.slice(0, at)).toMatch(guarded)
  expect(result.stdout.indexOf('whole_prediction(')).toBeGreaterThan(at + assignment.length + references.length)
})

it.for([
  ['rows', rows, 'copy_edge_row(', 3],
  ['predict', predict, 'average_pair(', 2],
  ['macroblock', '#include "h264dec.h"\n    if ((sl->pwt.use_weight == 2 && list0 && list1 &&\n', 'whole_mb(', 1],
  ['edges', '#include "h264dec.h"\n                if (fill_filter_caches(h, sl, mb_type))\n', 'skip_avc_filter(', 1],
] as const)('marks the changed FFmpeg source and guards the %s call sites', ([name, input, call, count]) => {
  const result = rewrite(name, input)
  expect(result.status, result.stderr).toBe(0)
  expect(result.stdout.split(call)).toHaveLength(count + 1)
  expect(result.stdout).toMatch(/^\/\* Modified by Cadence on \d{4}-\d{2}-\d{2} /)
  if (name === 'predict') {
    expect(result.stdout.split('set_prediction_row(')).toHaveLength(7)
    expect(result.stdout.split('set_prediction_motion(')).toHaveLength(2)
    expect(result.stdout.split('whole_prediction(')).toHaveLength(2)
    expect(result.stdout.indexOf('whole_prediction(')).toBeLessThan(result.stdout.indexOf('if (current_mv.pred_flag == PF_L0)'))
  }
  for (const line of new Set(input.trimEnd().split('\n'))) {
    expect(rewrite(name, input + line + '\n').status).toBe(1)
    expect(rewrite(name, input.replace(line + '\n', '')).status).toBe(1)
  }
})
