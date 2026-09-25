import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import {
  BORDER_CONSTANT, BORDER_REPLICATE, CV_32FC3, CV_64FC1, CV_8UC1, INTER_CUBIC, INTER_NEAREST, MORPH_ELLIPSE, Mat, WARP_INVERSE_MAP,
  dilate, getStructuringElement, initOpenCV, matFromArray, warpAffine,
} from '@banou/opencv-wasm'
import { cameraPath, worldAtlas } from '../src/pixel-drawings.ts'
import { addDrift, renderPlate, type LayerPlate, type PlateDrift } from '../src/pixel-plate.ts'

before(async () => { await initOpenCV() })

/** The render as it was before it cropped: the whole atlas warped, its whole unseen mask dilated. */
function wholeAtlas(plate: LayerPlate, width: number, height: number, position: { dx: number; dy: number }) {
  const { atlas } = plate
  using source = matFromArray(atlas.height, atlas.width, CV_32FC3, plate.data), warped = new Mat()
  using transform = matFromArray(2, 3, CV_64FC1, [1, 0, -(position.dx + atlas.x), 0, 1, -(position.dy + atlas.y)])
  warpAffine(source, warped, transform, { width, height }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
  const unseen = new Uint8Array(plate.count.length)
  for (let a = 0; a < unseen.length; a++) unseen[a] = plate.count[a] ? 0 : 255
  using holes = matFromArray(atlas.height, atlas.width, CV_8UC1, unseen), grown = new Mat(), sampled = new Mat()
  using kernel = getStructuringElement(MORPH_ELLIPSE, { width: 5, height: 5 })
  dilate(holes, grown, kernel)
  warpAffine(grown, sampled, transform, { width, height }, INTER_NEAREST | WARP_INVERSE_MAP, BORDER_CONSTANT, [255, 255, 255, 255])
  return { data: warped.data32F.slice(), known: Uint8Array.from(sampled.data, v => Number(v === 0)) }
}

const firstDifference = (a: ArrayLike<number>, b: ArrayLike<number>) => { for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return i; return a.length === b.length ? -1 : a.length }

// Not bit for bit: the crop shifts the warp's translation by whole pixels, and OpenCV forms the source
// coordinate in single precision, so the sub-pixel phase rounds differently in the sixth digit.
test('a render from the frame window alone matches the whole atlas within float rounding', () => {
  // A pan with sub-pixel steps, both ways, so frames sit at every atlas edge and at many phases.
  const W = 160, H = 90, steps = [3.37, 7.81, -2.25, 11.5, .5, -14.03, 9.99, 4.26].map((dx, i) => ({ dx, dy: i % 2 ? .71 : -1.18 }))
  const camera = cameraPath(W, H, steps), atlas = worldAtlas(camera), size = atlas.width * atlas.height
  let seed = 7
  const next = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32
  const plate: LayerPlate = { atlas, data: Float32Array.from({ length: size * 3 }, () => 255 * next()), count: Uint16Array.from({ length: size }, () => next() < .02 ? 0 : 5) }
  for (let frame = 0; frame < camera.positions.length; frame++) {
    const cropped = renderPlate(plate, camera, frame), whole = wholeAtlas(plate, W, H, camera.positions[frame])
    let largest = 0
    for (let i = 0; i < whole.data.length; i++) largest = Math.max(largest, Math.abs(cropped.data[i] - whole.data[i]))
    const k = firstDifference(cropped.known, whole.known)
    assert.ok(cropped.data.length === whole.data.length && largest < .01, `frame ${frame}: colors differ by up to ${largest}`)
    assert.ok(k < 0, `frame ${frame}: known differs first at ${k}`)
  }
})

/** The drift as it was added before its columns' weights were hoisted: per pixel and channel, a closure. */
function addDriftBefore(data: Float32Array, width: number, height: number, drift: PlateDrift, frame: number) {
  const { cell, columns, rows } = drift, grid = drift.frames[frame]
  for (let y = 0; y < height; y++) {
    const gy = Math.min(rows - 1, Math.max(0, (y + .5) / cell - .5)), y0 = Math.floor(gy), y1 = Math.min(rows - 1, y0 + 1), fy = gy - y0
    for (let x = 0; x < width; x++) {
      const gx = Math.min(columns - 1, Math.max(0, (x + .5) / cell - .5)), x0 = Math.floor(gx), x1 = Math.min(columns - 1, x0 + 1), fx = gx - x0, q = (y * width + x) * 3
      for (let c = 0; c < 3; c++) {
        const at = (cx: number, cy: number) => grid[(cy * columns + cx) * 3 + c]
        data[q + c] += (at(x0, y0) * (1 - fx) + at(x1, y0) * fx) * (1 - fy) + (at(x0, y1) * (1 - fx) + at(x1, y1) * fx) * fy
      }
    }
  }
}

test('the hoisted drift adds exactly what the per-pixel one did', () => {
  let seed = 3
  const next = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32
  for (const [width, height, cell] of [[200, 120, 64], [131, 77, 16], [64, 64, 64], [37, 250, 32]]) {
    const columns = Math.ceil(width / cell), rows = Math.ceil(height / cell)
    const drift: PlateDrift = { cell, columns, rows, frames: [Float32Array.from({ length: columns * rows * 3 }, () => 20 * next() - 10)] }
    const base = Float32Array.from({ length: width * height * 3 }, () => 255 * next()), before = base.slice(), after = base.slice()
    addDriftBefore(before, width, height, drift, 0); addDrift(after, width, height, drift, 0)
    const d = firstDifference(before, after)
    assert.ok(d < 0, `${width} x ${height} on ${cell} px cells: differs first at ${d}, ${after[d]} against ${before[d]}`)
  }
})

test('a 1080p frame takes its drift in well under a fifth of a second', () => {
  // The per-pixel closure took 1.3 s here, on every render of every stage; hoisted, 16 ms (2026-09-26).
  const width = 1920, height = 1080, cell = 64, columns = Math.ceil(width / cell), rows = Math.ceil(height / cell)
  const drift: PlateDrift = { cell, columns, rows, frames: [new Float32Array(columns * rows * 3).fill(1.5)] }, data = new Float32Array(width * height * 3)
  addDrift(data, width, height, drift, 0)
  const started = performance.now()
  addDrift(data, width, height, drift, 0)
  const elapsed = performance.now() - started
  assert.ok(elapsed < 200, `${elapsed.toFixed(0)} ms`)
})
