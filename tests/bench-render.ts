// Usage: node --import tsx tests/bench-render.ts
// Times a plate render at market-pan scale, with and without its lighting drift, and the drift alone.
import { initOpenCV } from '@banou/opencv-wasm'
import { cameraPath, worldAtlas } from '../src/pixel-drawings.ts'
import { addDrift, renderPlate, type LayerPlate } from '../src/pixel-plate.ts'
await initOpenCV()
const W = 1920, H = 1080, camera = cameraPath(W, H, Array.from({ length: 116 }, () => ({ dx: -15.2, dy: .01 }))), atlas = worldAtlas(camera), size = atlas.width * atlas.height
const plate: LayerPlate = { atlas, data: Float32Array.from({ length: size * 3 }, (_, i) => i % 251), count: new Uint16Array(size).fill(5) }
const cell = 64, columns = Math.ceil(W / cell), rows = Math.ceil(H / cell)
const drift = { cell, columns, rows, frames: Array.from({ length: 117 }, () => new Float32Array(columns * rows * 3).fill(1.5)) }
const time = (label: string, run: () => void, n = 5) => { run(); const t = performance.now(); for (let i = 0; i < n; i++) run(); console.log(label, ((performance.now() - t) / n).toFixed(1), 'ms') }
time('render without drift', () => renderPlate(plate, camera, 50))
time('render with drift', () => renderPlate({ ...plate, drift }, camera, 50))
const data = new Float32Array(W * H * 3)
time('addDrift alone', () => addDrift(data, W, H, drift, 50))
