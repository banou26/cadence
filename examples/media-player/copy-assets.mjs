import { copyFile, mkdir } from 'node:fs/promises'

await mkdir('public', { recursive: true })
for (const file of ['worker.js', 'libav.wasm', 'libav-jspi.wasm']) {
  await copyFile('node_modules/libav-wasm/build/' + file, 'public/' + (file === 'worker.js' ? 'libav-worker.js' : file))
}
