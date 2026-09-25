import { readFile } from 'node:fs/promises'
import { IMREAD_UNCHANGED, decodeImage, initOpenCV } from '@banou/opencv-wasm'
import { writePreview } from '../src/io.ts'
// Usage: node --import tsx tests/cel-sheet.ts <out.png> <cel.png>...
// Exported cels side by side over a flat magenta, so what a cel carries shows against what it leaves out.
await initOpenCV()
const [out, ...files] = process.argv.slice(2)
// Cels are 16-bit BGRA as OpenCV decodes them; 8-bit images are read as they are.
const cels = await Promise.all(files.map(async file => {
  using image = decodeImage(await readFile(file), IMREAD_UNCHANGED)
  const wide = image.data16U.length === image.cols * image.rows * image.channels()
  return { width: image.cols, height: image.rows, channels: image.channels(), data: wide ? Float32Array.from(image.data16U, v => v / 257) : Float32Array.from(image.data) }
}))
const gap = 8, width = cels.reduce((n, c) => n + c.width + gap, 0), height = Math.max(...cels.map(c => c.height)), image = new Uint8Array(width * height * 3)
for (let p = 0; p < width * height; p++) image.set([200, 0, 200], p * 3)
let left = 0
for (const cel of cels) {
  for (let y = 0; y < cel.height; y++) for (let x = 0; x < cel.width; x++) {
    const q = (y * cel.width + x) * cel.channels, a = cel.channels === 4 ? cel.data[q + 3] / 255 : 1, o = (y * width + left + x) * 3
    for (let c = 0; c < 3; c++) image[o + c] = Math.round(cel.data[q + c] * a + image[o + c] * (1 - a))
  }
  left += cel.width + gap
}
await writePreview(out, width, height, image)
