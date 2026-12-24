import type { Plugin } from 'vite-plus'

import { spawn } from 'node:child_process'
import { createReadStream, mkdirSync, statSync, writeFileSync } from 'node:fs'
import { join, normalize } from 'node:path'

import { defineConfig } from 'vite-plus'

const golden = process.env.CADENCE_GOLDEN
const out = process.env.CADENCE_OUT
const video = process.env.CADENCE_VIDEO
// The pages read over 100 GB in a gate. In Node's own chunks of 64 KB that took twice the processor time (25 Dec 2026).
const CHUNK = 1 << 20

// GET /y/<first>/<count>: the Y plane of source frames first .. first + count - 1 (gray10le, one frame after another),
// decoded in software and seeked as episode.decode seeks, for the luma no way Chrome offers keeps (spec 2.3, rule 3).
const yPlanes = (first: number, count: number, res: import('node:http').ServerResponse) => {
  const t = Math.max(0, (first - 0.5) * 1001 / 24000)
  const ffmpeg = spawn('ffmpeg', ['-v', 'error', '-nostdin', '-threads', '4', '-ss', t.toFixed(6), '-i', video!, '-map', '0:v:0',
    '-frames:v', String(count), '-fps_mode', 'passthrough', '-enc_time_base', 'demux', '-vf', 'extractplanes=y', '-f', 'rawvideo',
    '-pix_fmt', 'gray10le', '-'], { stdio: ['ignore', 'pipe', 'inherit'] })
  res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': count * 1920 * 1080 * 2 })
  ffmpeg.stdout.pipe(res)
  res.on('close', () => ffmpeg.kill('SIGKILL'))
}

// GET /golden/<path> serves the reference's arrays from $CADENCE_GOLDEN, POST /out/<name> writes a page's result under
// $CADENCE_OUT/results: the arrays are never in git, and the page has no other way to the disk.
const rig = (): Plugin => ({
  name: 'cadence-rig',
  configureServer: (server) => {
    server.middlewares.use((req, res, next) => {
      const url = new URL(req.url ?? '/', 'http://127.0.0.1')
      res.setHeader('Cache-Control', 'no-store')
      if (req.method === 'GET' && url.pathname.startsWith('/golden/')) {
        const path = normalize(decodeURIComponent(url.pathname.slice('/golden/'.length)))
        if (!golden || path.startsWith('..')) return void res.writeHead(404).end()
        const file = join(golden, path)
        const size = (() => {
          try {
            return statSync(file).size
          } catch {
            return -1
          }
        })()
        if (size < 0) return void res.writeHead(404).end(`missing ${path}: tools/golden.py writes it`)
        // one range of bytes (`bytes=a-b`), for a page that reads a stream or its ground truth from a point it seeks to
        const range = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? '')
        if (range) {
          const start = Number(range[1]), end = Math.min(size - 1, range[2] ? Number(range[2]) : size - 1)
          if (start > end) return void res.writeHead(416, { 'Content-Range': `bytes */${size}` }).end()
          res.writeHead(206, { 'Content-Type': 'application/octet-stream', 'Content-Length': end - start + 1, 'Content-Range': `bytes ${start}-${end}/${size}` })
          return void createReadStream(file, { start, end, highWaterMark: CHUNK }).pipe(res)
        }
        res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': size })
        return void createReadStream(file, { highWaterMark: CHUNK }).pipe(res)
      }
      const y = /^\/y\/(\d+)\/(\d+)$/.exec(url.pathname)
      if (req.method === 'GET' && y) {
        if (!video) return void res.writeHead(404).end('CADENCE_VIDEO is unset')
        return yPlanes(Number(y[1]), Number(y[2]), res)
      }
      if (req.method === 'POST' && url.pathname.startsWith('/out/')) {
        const name = url.pathname.slice('/out/'.length)
        if (!out || !/^[\w.-]+(\/[\w.-]+)*$/.test(name) || name.includes('..')) return void res.writeHead(400).end()
        const chunks: Buffer[] = []
        req.on('data', (chunk: Buffer) => chunks.push(chunk))
        req.on('end', () => {
          const file = join(out, 'results', name)
          mkdirSync(join(file, '..'), { recursive: true })
          writeFileSync(file, Buffer.concat(chunks))
          res.writeHead(204).end()
        })
        return
      }
      next()
    })
  },
})

export default defineConfig({
  fmt: { semi: false, singleQuote: true },
  lint: {
    jsPlugins: [{ name: 'vite-plus', specifier: 'vite-plus/oxlint-plugin' }],
    rules: {
      'vite-plus/prefer-vite-plus-imports': 'error',
      'no-var': 'error',
      'prefer-const': 'error',
    },
    options: { typeAware: true, typeCheck: true },
  },
  plugins: [rig()],
  server: { host: '127.0.0.1', strictPort: true },
  test: {
    projects: [
      {
        extends: true,
        test: {
          name: 'unit',
          include: ['tests/**/*.test.ts'],
          exclude: ['tests/**/*.gpu.test.ts'],
          // the slowest take up to two seconds alone, and over the default 5 on a loaded machine
          testTimeout: 30_000,
        },
      },
      // Only inside rig/run.sh, which sets CADENCE_RIG_CDP: the runner by itself can never start a browser.
      ...(process.env.CADENCE_RIG_CDP
        ? [{
          extends: true as const,
          test: {
            name: 'gpu',
            include: ['tests/**/*.gpu.test.ts'],
            fileParallelism: false,
            maxWorkers: 1,
            testTimeout: 120_000,
            hookTimeout: 120_000,
          },
        }]
        : []),
      // Only with CADENCE_GPU_LOCAL=1 (npm run test:gpu-local), on a machine without the rig: tests/rig.ts starts a dev
      // server and Playwright's own Chromium, headless and muted, for each harness. Only the files listed run there.
      ...(process.env.CADENCE_GPU_LOCAL === '1'
        ? [{
          extends: true as const,
          test: {
            name: 'gpu-local',
            include: ['tests/stages.gpu.test.ts', 'tests/pinned.gpu.test.ts', 'tests/kernels.gpu.test.ts',
              'tests/source/i420.gpu.test.ts', 'tests/source/size.gpu.test.ts', 'tests/render/kept.gpu.test.ts'],
            fileParallelism: false,
            maxWorkers: 1,
            testTimeout: 300_000,
            hookTimeout: 120_000,
          },
        }]
        : []),
    ],
  },
})
