import { createServer, type IncomingMessage, type ServerResponse } from 'node:http'
import { mkdir, readFile, readdir, stat, writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { build } from 'esbuild'
import { CV_8UC4, IMREAD_UNCHANGED, decodeImage, encodeImage, initOpenCV, matFromArray } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { pixelFrame } from '../src/pixel-frame.ts'
import { frameOffset } from '../src/pixel-drawings.ts'
// Usage: node --import tsx labeler/server.ts [shot] [port] [labels directory]
// PROPOSAL=<dir> names the masks a layer can start from (f<t>.mask.bin, nonzero where anything animated shows), by
// default work/reference/<shot>/combine/e-and: where the anime segmenter and SAM 2.1 agree.
// The layer labeller (labeler/README.md): serves the shot's frames, its camera, the reference plate and change map,
// and reads and writes the hand labels, one byte a pixel in frame coordinates, under
// work/reference/<shot>/manual/f<frame>.labels.bin, or the directory given (scripted checks use their own, never the
// owner's). Listens on 127.0.0.1 only.
await initOpenCV()
const shot = process.argv[2] ?? 'market-pan', port = Number(process.argv[3] ?? 4610)
const root = fileURLToPath(new URL('..', import.meta.url)), reference = `${root}work/reference/${shot}`
const manual = process.argv[4] ?? `${reference}/manual`, cache = `${reference}/labeler-cache`, proposal = process.env.PROPOSAL ?? `${reference}/combine/e-and`
await mkdir(manual, { recursive: true }); await mkdir(cache, { recursive: true })
const paths = await discoverFrames(`${root}work/shots/${shot}`)
const camera = JSON.parse(await readFile(`${reference}/camera/camera.json`, 'utf8')), atlas = JSON.parse(await readFile(`${reference}/camera/atlas.json`, 'utf8'))
const offsets = paths.map((_, t) => frameOffset(camera, atlas, t))
/** The newest reference plate on disk. */
const platePath = await (async () => {
  for (const dir of ['plate2', 'plate1']) try { await stat(`${reference}/${dir}/plate.png`); return `${reference}/${dir}/plate.png` } catch { /* next */ }
  return undefined
})()
const layers = [
  { id: 2, name: 'woman', color: '#ff4d4d', key: '1' },
  { id: 3, name: 'girl', color: '#3ddc84', key: '2' },
  { id: 4, name: 'green', color: '#4d8dff', key: '3' },
  { id: 5, name: 'red', color: '#ffd23d', key: '4' },
  { id: 6, name: 'armored', color: '#3de0e0', key: '5' },
  { id: 7, name: 'hood', color: '#e05cff', key: '6' },
  // Everything a composited layer holds, whichever figure: the reference the animated masks are scored against.
  { id: 8, name: 'animated', color: '#ff9f1c', key: '7' },
]
/**
 * A frame as raw 8-bit RGBA, row after row, made once and kept on disk: the page draws it without decoding anything
 * (a 16-bit PNG took the server 0.9 s a frame, then the page 80 ms more to decode the 8-bit one it was sent).
 */
const converting = new Map<number, Promise<Buffer>>()
function frameRgba(t: number): Promise<Buffer> {
  if (!converting.has(t)) converting.set(t, (async () => {
    const file = `${cache}/f${t}.rgba`
    try { return await readFile(file) } catch { /* make it */ }
    const frame = pixelFrame(await readFrame(paths[t])), rgba = Buffer.alloc(frame.width * frame.height * 4), d = frame.data
    for (let p = 0, q = 0; q < d.length; p += 4, q += 3) {
      rgba[p] = Math.max(0, Math.min(255, Math.round(d[q + 2]))); rgba[p + 1] = Math.max(0, Math.min(255, Math.round(d[q + 1]))); rgba[p + 2] = Math.max(0, Math.min(255, Math.round(d[q]))); rgba[p + 3] = 255
    }
    await writeFile(file, rgba)
    return rgba
  })().finally(() => converting.delete(t)))
  return converting.get(t)!
}
// Every frame made ahead in the background, so no visit waits on a conversion.
;(async () => {
  const started = Date.now()
  for (let t = 0; t < paths.length; t++) await frameRgba(t)
  console.log(`all ${paths.length} frames ready in ${((Date.now() - started) / 1000).toFixed(0)} s`)
})()
/** The reference plate as an 8-bit PNG with alpha, over the world atlas. */
async function platePng() {
  const file = `${cache}/plate.png`
  try { return await readFile(file) } catch { /* make it */ }
  if (!platePath) return undefined
  using plate = decodeImage(new Uint8Array(await readFile(platePath)), IMREAD_UNCHANGED)
  using mat = matFromArray(plate.rows, plate.cols, CV_8UC4, Uint8Array.from(plate.data16U, v => v >> 8))
  const png = Buffer.from(encodeImage('.png', mat))
  await writeFile(file, png)
  return png
}
const changes = await readFile(`${reference}/motion/changes.bin`).catch(() => undefined), packed = Math.ceil(atlas.width * atlas.height / 8)
async function bundle() {
  const result = await build({ entryPoints: [`${root}labeler/app/main.ts`], bundle: true, write: false, format: 'esm', sourcemap: 'inline', target: 'es2022' })
  return result.outputFiles[0].text
}
const send = (res: ServerResponse, status: number, type: string, body: string | Uint8Array) => { res.writeHead(status, { 'content-type': type, 'cache-control': 'no-store' }); res.end(body) }
const readBody = (req: IncomingMessage) => new Promise<Buffer>((resolve, reject) => { const parts: Buffer[] = []; req.on('data', c => parts.push(c)); req.on('end', () => resolve(Buffer.concat(parts))); req.on('error', reject) })
const size = camera.width * camera.height
const server = createServer(async (req, res) => {
  try {
    const url = new URL(req.url ?? '/', 'http://localhost'), path = url.pathname
    if (path === '/') return send(res, 200, 'text/html', await readFile(`${root}labeler/app/index.html`))
    if (path === '/app.js') return send(res, 200, 'text/javascript', await bundle())
    if (path === '/api/shot') {
      const saved = (await readdir(manual)).flatMap(f => /^f(\d+)\.labels\.bin$/.exec(f)?.[1] ?? []).map(Number).sort((a, b) => a - b)
      const keyframes = (await readdir(`${reference}/frames`).catch(() => [] as string[])).flatMap(f => /^f(\d+)\.labels\.bin$/.exec(f)?.[1] ?? []).map(Number).sort((a, b) => a - b)
      return send(res, 200, 'application/json', JSON.stringify({ shot, count: paths.length, width: camera.width, height: camera.height, atlas, offsets, positions: camera.positions, layers, saved, keyframes, plate: !!platePath, changes: !!changes, proposal: proposal.replace(root, '') }))
    }
    // Per saved frame, how many pixels each layer has, for the timeline.
    if (path === '/api/stats') {
      const stats: Record<string, Record<string, number>> = {}
      for (const f of await readdir(manual)) {
        const t = /^f(\d+)\.labels\.bin$/.exec(f)?.[1]
        if (!t) continue
        const bytes = await readFile(`${manual}/${f}`), c: Record<string, number> = {}
        for (const v of bytes) if (v > 1) c[v] = (c[v] ?? 0) + 1
        stats[t] = c
      }
      return send(res, 200, 'application/json', JSON.stringify(stats))
    }
    let m = /^\/api\/frame\/(\d+)\.rgba$/.exec(path)
    if (m) return send(res, 200, 'application/octet-stream', await frameRgba(Number(m[1])))
    if (path === '/api/plate.png') { const png = await platePng(); return png ? send(res, 200, 'image/png', png) : send(res, 404, 'text/plain', 'no plate') }
    // The world points that changed from frame t - 1 to frame t, packed a bit each in atlas order.
    m = /^\/api\/changes\/(\d+)$/.exec(path)
    if (m) {
      const t = Number(m[1])
      if (!changes || t < 1 || t >= paths.length) return send(res, 404, 'text/plain', 'no change map')
      return send(res, 200, 'application/octet-stream', changes.subarray((t - 1) * packed, t * packed))
    }
    m = /^\/api\/labels\/(\d+)$/.exec(path)
    if (m) {
      const t = Number(m[1]), file = `${manual}/f${t}.labels.bin`
      if (req.method === 'PUT') {
        const body = await readBody(req)
        if (body.length !== size) return send(res, 400, 'text/plain', `expected ${size} bytes, got ${body.length}`)
        await writeFile(file, body)
        return send(res, 200, 'text/plain', 'saved')
      }
      // No labels yet is an answer, not an error: 204.
      try { return send(res, 200, 'application/octet-stream', await readFile(file)) } catch { res.writeHead(204); return res.end() }
    }
    // The proposal's mask of a frame, a starting point for the animated layer; none is an answer too: 204.
    m = /^\/api\/proposal\/(\d+)$/.exec(path)
    if (m) { try { return send(res, 200, 'application/octet-stream', await readFile(`${proposal}/f${m[1]}.mask.bin`)) } catch { res.writeHead(204); return res.end() } }
    // The labels made before this tool (tests/reference/sheet.ts's frame maps), as a starting point.
    m = /^\/api\/import\/(\d+)$/.exec(path)
    if (m) { try { return send(res, 200, 'application/octet-stream', await readFile(`${reference}/frames/f${m[1]}.labels.bin`)) } catch { res.writeHead(204); return res.end() } }
    send(res, 404, 'text/plain', 'not found')
  } catch (error) {
    console.error(error)
    send(res, 500, 'text/plain', String(error))
  }
})
server.listen(port, '127.0.0.1', () => console.log(`labeller for ${shot} at http://127.0.0.1:${port}/ (labels in ${manual})`))
