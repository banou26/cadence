// Usage: MODEL=isnet|toonout SIDE=540 node --import tsx tests/reference/novel-seg-infer.ts <out name> [first] [last]
// Runs a pretrained anime character segmenter on market-pan's frames, on square tiles of SIDE px over the world
// boxes where anything is redrawn (roi.json, from tests/reference/novel-seg.ts roi, through the solved camera), and
// writes three maps a frame, one byte a pixel in frame coordinates, 0 outside the tiles, into
// work/reference/market-pan/novel/seg/<out name>/: f<t>.mean.bin (the tiles' mean where they overlap), f<t>.max.bin
// (their maximum) and f<t>.seen.bin (1 where any tile saw the pixel). Tiles overlap by half. FLIP=1 also runs every
// tile mirrored and averages the two. WHOLE=1 tiles the whole frame instead of the boxes.
// The environment lives untracked in work/reference/market-pan/novel/seg/env/ (package.json there: onnxruntime-node
// 1.30): MODEL isnet is isnetis.onnx from huggingface.co/skytnt/anime-seg at commit 493cb60 (Apache-2.0, sha256
// f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99; input RGB 0..1, letterboxed to 1024 as its own
// inference does); toonout is birefnet-toonout.onnx from huggingface.co/sprited/birefnet-toonout-onnx at 2ded6fe (MIT,
// ImageNet normalised). GPU=1 runs on CUDA, with LD_LIBRARY_PATH=<env>/cuda/lib:/run/opengl-driver/lib and the CUDA 13
// libraries of env/cuda/wheels/list.txt; without it, the CPU. The whole shot takes a few minutes on the GPU.
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { CV_32FC1, CV_32FC3, INTER_AREA, INTER_LINEAR, Mat, initOpenCV, matFromArray, resize } from '@banou/opencv-wasm'
const root = fileURLToPath(new URL('../..', import.meta.url)), seg = `${root}work/reference/market-pan/novel/seg`, envDir = `${seg}/env`
const ort = createRequire(`${envDir}/package.json`)('onnxruntime-node')
await initOpenCV()
const [name = 'isnet540', firstText = '0', lastText = '116'] = process.argv.slice(2)
const model = process.env.MODEL ?? 'isnet', side = Number(process.env.SIDE ?? 540), flip = process.env.FLIP === '1'
const W = 1920, H = 1080, S = 1024, ref = `${root}work/reference/market-pan`, out = `${seg}/${name}`
mkdirSync(out, { recursive: true })
const session = await ort.InferenceSession.create(`${envDir}/${model === 'toonout' ? 'birefnet-toonout.onnx' : 'isnetis.onnx'}`,
  { intraOpNumThreads: 6, executionProviders: process.env.GPU === '1' ? [{ name: 'cuda', deviceId: 0 }, 'cpu'] : ['cpu'] })
const camera = JSON.parse(readFileSync(`${ref}/camera/camera.json`, 'utf8')), atlas = JSON.parse(readFileSync(`${ref}/camera/atlas.json`, 'utf8'))
const boxes: { x: number; y: number; width: number; height: number }[] = JSON.parse(readFileSync(`${seg}/roi.json`, 'utf8')).boxes
const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]

const resized = (data: Float32Array, w: number, h: number, channels: 1 | 3, ow: number, oh: number) => {
  if (w === ow && h === oh) return data
  using m = matFromArray(h, w, channels === 3 ? CV_32FC3 : CV_32FC1, data), r = new Mat()
  resize(m, r, { width: ow, height: oh }, 0, 0, ow < w ? INTER_AREA : INTER_LINEAR)
  return r.data32F.slice()
}
/** The model on a w x h RGB crop (0..1), placed centred in the square input; the mask back at w x h. */
const run = async (crop: Float32Array, w: number, h: number, mirror: boolean) => {
  const scale = S / Math.max(w, h), sw = Math.round(w * scale), sh = Math.round(h * scale), px = (S - sw) >> 1, py = (S - sh) >> 1
  const small = resized(crop, w, h, 3, sw, sh), input = new Float32Array(3 * S * S)
  const normal = model === 'toonout'
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
    const from = (y * sw + (mirror ? sw - 1 - x : x)) * 3
    for (let c = 0; c < 3; c++) input[c * S * S + (y + py) * S + x + px] = normal ? (small[from + c] - mean[c]) / std[c] : small[from + c]
  }
  const result = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, S, S]) })
  const mask: Float32Array = result[session.outputNames[0]].data, cut = new Float32Array(sw * sh)
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) cut[y * sw + x] = mask[(y + py) * S + (mirror ? sw - 1 - x : x) + px]
  return resized(cut, sw, sh, 1, w, h)
}
/** Tile starts along a span [from, to) of the frame: tiles of `side`, overlapping by half, the last flush with the span's end. */
const starts = (from: number, to: number, side: number, limit: number) => {
  const length = to - from
  if (length <= side) return [Math.max(0, Math.min(limit - side, Math.round((from + to - side) / 2)))]
  const n = Math.ceil((length - side) / (side / 2)) + 1, list: number[] = []
  for (let i = 0; i < n; i++) list.push(Math.round(from + i * (length - side) / (n - 1)))
  return list
}
for (let t = Number(firstText); t <= Number(lastText); t++) {
  const raw = readFileSync(`${ref}/labeler-cache/f${t}.rgba`), began = performance.now()
  const sum = new Float32Array(W * H), hits = new Uint16Array(W * H), top = new Float32Array(W * H)
  const ox = -Math.round(camera.positions[t].dx) - atlas.x, oy = -Math.round(camera.positions[t].dy) - atlas.y
  const spans = process.env.WHOLE === '1' ? [{ x0: 0, y0: 0, x1: W, y1: H }]
    : boxes.map(b => ({ x0: Math.max(0, b.x - ox), y0: Math.max(0, b.y - oy), x1: Math.min(W, b.x + b.width - ox), y1: Math.min(H, b.y + b.height - oy) })).filter(s => s.x1 - s.x0 >= 32 && s.y1 - s.y0 >= 32)
  let tiles = 0
  for (const span of spans) for (const y0 of starts(span.y0, span.y1, Math.min(side, H), H)) for (const x0 of starts(span.x0, span.x1, Math.min(side, W), W)) {
    const w = Math.min(side, W - x0), h = Math.min(side, H - y0), crop = new Float32Array(w * h * 3)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) crop[(y * w + x) * 3 + c] = raw[((y0 + y) * W + x0 + x) * 4 + c] / 255
    let m = await run(crop, w, h, false)
    if (flip) { const n = await run(crop, w, h, true); m = m.map((v, k) => (v + n[k]) / 2) }
    tiles++
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const p = (y0 + y) * W + x0 + x, v = m[y * w + x]
      sum[p] += v; hits[p]++; if (v > top[p]) top[p] = v
    }
  }
  const byte = (v: number) => Math.max(0, Math.min(255, Math.round(v * 255)))
  writeFileSync(`${out}/f${t}.mean.bin`, Uint8Array.from(sum, (v, p) => hits[p] ? byte(v / hits[p]) : 0))
  writeFileSync(`${out}/f${t}.max.bin`, Uint8Array.from(top, byte))
  // Coverage: which pixels any tile saw (a pixel no tile saw is not a vote for the plate).
  writeFileSync(`${out}/f${t}.seen.bin`, Uint8Array.from(hits, v => Number(v > 0)))
  console.log(`${name} f${t} ${tiles} tiles ${(performance.now() - began).toFixed(0)} ms`)
}
