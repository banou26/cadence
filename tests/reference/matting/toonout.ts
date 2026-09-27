// Usage: SIDE=384 FLIP=1 node --import tsx tests/reference/matting/toonout.ts <out name> [first] [last]
// ToonOut (BiRefNet fine tuned for anime, birefnet-toonout.onnx from huggingface.co/sprited/birefnet-toonout-onnx at
// 2ded6fe, MIT, the segmenter track's environment work/reference/market-pan/novel/seg/env, read only) on square tiles of
// SIDE px over the crops round the v20 masks (work/reference/market-pan/matting/boxes.json, written by boxes.py), tiles
// overlapping by half, each tile resized to the model's 1024 input, so a 384 px tile is seen at 2.7 times the frame's
// resolution and thin gaps the character segmenter fills can open. Writes f<t>.toon.u8 (the tiles' mean, one byte a pixel in frame coordinates)
// and f<t>.seen.u8 (1 where a tile saw the pixel) into work/reference/market-pan/matting/<out name>/. It is used only as
// a vote on holes inside a mask, never as a mask: it keeps every foreground object (wagons, barrels) as foreground.
// Records SIDE and FLIP in <out>/knobs.json (toon384 was made with SIDE=384 FLIP=1 before it did).
// Run with LD_LIBRARY_PATH=<seg env>/cuda/lib:/run/opengl-driver/lib for the GPU.
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { CV_32FC1, CV_32FC3, INTER_AREA, INTER_CUBIC, Mat, initOpenCV, matFromArray, resize } from '@banou/opencv-wasm'
const root = fileURLToPath(new URL('../../..', import.meta.url)), ref = `${root}work/reference/market-pan`, envDir = `${ref}/novel/seg/env`
const ort = createRequire(`${envDir}/package.json`)('onnxruntime-node')
await initOpenCV()
const [name = 'toon384', firstText = '0', lastText = '116'] = process.argv.slice(2)
const side = Number(process.env.SIDE ?? 384), flip = process.env.FLIP === '1', W = 1920, H = 1080, S = 1024, out = `${ref}/matting/${name}`
mkdirSync(out, { recursive: true })
writeFileSync(`${out}/knobs.json`, JSON.stringify({ side, flip, boxes: `${ref}/matting/boxes.json`, model: `${envDir}/birefnet-toonout.onnx`, frames: [Number(firstText), Number(lastText)], command: process.argv.slice(1).join(' ') }, null, 1))
const session = await ort.InferenceSession.create(`${envDir}/birefnet-toonout.onnx`, { intraOpNumThreads: 6, executionProviders: [{ name: 'cuda', deviceId: 0 }, 'cpu'] })
const boxes: Record<string, number[][]> = JSON.parse(readFileSync(`${ref}/matting/boxes.json`, 'utf8'))
const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]
const resized = (data: Float32Array, w: number, h: number, channels: 1 | 3, ow: number, oh: number) => {
  if (w === ow && h === oh) return data
  using m = matFromArray(h, w, channels === 3 ? CV_32FC3 : CV_32FC1, data), r = new Mat()
  resize(m, r, { width: ow, height: oh }, 0, 0, ow < w ? INTER_AREA : INTER_CUBIC)
  return r.data32F.slice()
}
const run = async (crop: Float32Array, w: number, h: number, mirror: boolean) => {
  const big = resized(crop, w, h, 3, S, S), input = new Float32Array(3 * S * S)
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const from = (y * S + (mirror ? S - 1 - x : x)) * 3
    for (let c = 0; c < 3; c++) input[c * S * S + y * S + x] = (big[from + c] - mean[c]) / std[c]
  }
  const result = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, S, S]) })
  const raw: Float32Array = result[session.outputNames[0]].data, back = new Float32Array(S * S)
  // The export ends in logits or in a sigmoid depending on the build; values outside 0..1 mean logits.
  let lo = Infinity, hi = -Infinity
  for (const v of raw) { if (v < lo) lo = v; if (v > hi) hi = v }
  const logits = lo < -0.01 || hi > 1.01
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const v = raw[y * S + (mirror ? S - 1 - x : x)]; back[y * S + x] = logits ? 1 / (1 + Math.exp(-v)) : v }
  return resized(back, S, S, 1, w, h)
}
const starts = (from: number, to: number, limit: number) => {
  const length = to - from
  if (length <= side) return [Math.max(0, Math.min(limit - side, Math.round((from + to - side) / 2)))]
  const n = Math.ceil((length - side) / (side / 2)) + 1, list: number[] = []
  for (let i = 0; i < n; i++) list.push(Math.round(from + i * (length - side) / (n - 1)))
  return list
}
for (let t = Number(firstText); t <= Number(lastText); t++) {
  const raw = readFileSync(`${ref}/labeler-cache/f${t}.rgba`), began = performance.now()
  const sum = new Float32Array(W * H), hits = new Uint16Array(W * H)
  let tiles = 0
  for (const [x0b, y0b, x1b, y1b] of boxes[t] ?? []) for (const y0 of starts(y0b, y1b, H)) for (const x0 of starts(x0b, x1b, W)) {
    const w = Math.min(side, W - x0), h = Math.min(side, H - y0), crop = new Float32Array(w * h * 3)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) crop[(y * w + x) * 3 + c] = raw[((y0 + y) * W + x0 + x) * 4 + c] / 255
    let m = await run(crop, w, h, false)
    if (flip) { const n = await run(crop, w, h, true); m = m.map((v, k) => (v + n[k]) / 2) }
    tiles++
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const p = (y0 + y) * W + x0 + x; sum[p] += m[y * w + x]; hits[p]++ }
  }
  writeFileSync(`${out}/f${t}.toon.u8`, Uint8Array.from(sum, (v, p) => hits[p] ? Math.max(0, Math.min(255, Math.round(v / hits[p] * 255))) : 0))
  writeFileSync(`${out}/f${t}.seen.u8`, Uint8Array.from(hits, v => Number(v > 0)))
  console.log(`f${t} ${tiles} tiles ${((performance.now() - began) / 1000).toFixed(1)} s`)
}
