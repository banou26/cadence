import { spawn } from 'node:child_process'
import { createHash, randomUUID } from 'node:crypto'
import { readFile, readdir, rename, rm, writeFile } from 'node:fs/promises'
import { basename, dirname, join } from 'node:path'
import {
  CV_8U, CV_8UC3, CV_16U, CV_16UC1, CV_16UC3, CV_16UC4, IMREAD_UNCHANGED,
  INTER_AREA, Mat, decodeImage, encodeImage, matFromArray, resize,
} from '@banou/opencv-wasm'
import type { AnalysisFrame, SourceFrame } from './types.ts'

function dimensions(width: number, height: number, length: number, channels: number): void {
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1
    || !Number.isSafeInteger(width * height * channels) || length !== width * height * channels) {
    throw new RangeError('Pixel data must match positive integer image dimensions')
  }
}

/** A shot is a complete zero-based numbered sequence, never a silently sampled directory. */
export async function discoverFrames(directory: string): Promise<string[]> {
  const entries = await readdir(directory, { withFileTypes: true })
  const numbered = entries.filter(entry => entry.isFile()).flatMap(entry => {
    const match = /^f(\d+)\.png$/.exec(entry.name)
    if (!match) {
      if (/^f.*\.png$/i.test(entry.name)) throw new Error(`Invalid frame filename: ${entry.name}`)
      return []
    }
    const index = Number(match[1])
    if (!Number.isSafeInteger(index)) throw new Error(`Invalid frame index: ${entry.name}`)
    return [{ index, name: entry.name }]
  }).sort((a, b) => a.index - b.index)
  if (numbered.length < 2) throw new Error('A shot requires at least two numbered PNG frames')
  for (let i = 0; i < numbered.length; i++) {
    if (numbered[i].index !== i) {
      throw new Error(`Frame sequence must start at zero and be contiguous: expected ${i}, found ${numbered[i].name}`)
    }
  }
  return numbered.map(entry => join(directory, entry.name))
}

function decodeSource(encoded: Uint8Array, path: string): SourceFrame {
  using decoded = decodeImage(encoded, IMREAD_UNCHANGED)
  if (decoded.empty() || decoded.cols < 1 || decoded.rows < 1 || decoded.channels() !== 3) {
    throw new Error(`Expected a nonempty three-channel source image: ${path}`)
  }
  let data: Uint16Array
  if (decoded.depth() === CV_16U) data = decoded.data16U.slice()
  else if (decoded.depth() === CV_8U) data = Uint16Array.from(decoded.data, value => value * 257)
  else throw new Error(`Expected an unsigned 8-bit or 16-bit source image: ${path}`)
  dimensions(decoded.cols, decoded.rows, data.length, 3)
  return { width: decoded.cols, height: decoded.rows, data }
}

/** Decode and hash the same file bytes. Caller initializes OpenCV once. */
export async function readFrameSnapshot(path: string): Promise<{ frame: SourceFrame; sha256: string }> {
  const encoded = await readFile(path)
  const sha256 = createHash('sha256').update(encoded).digest('hex')
  return { frame: decodeSource(encoded, path), sha256 }
}

/** Verify the captured source identity before decoding; pixels never borrow WASM memory. */
export async function readFrame(path: string, expectedSha256?: string): Promise<SourceFrame> {
  const encoded = await readFile(path)
  if (expectedSha256 !== undefined && createHash('sha256').update(encoded).digest('hex') !== expectedSha256) {
    throw new Error(`Source frame changed since analysis (SHA-256 mismatch): ${path}`)
  }
  return decodeSource(encoded, path)
}

/** Resize source precision first, then quantize the analysis copy; never upscale. */
export function analysisFrame(frame: SourceFrame, maxWidth: number): AnalysisFrame {
  dimensions(frame.width, frame.height, frame.data.length, 3)
  if (!Number.isSafeInteger(maxWidth) || maxWidth < 1) throw new RangeError('Analysis width must be a positive integer')
  const width = Math.min(frame.width, maxWidth)
  const height = Math.max(1, Math.round(frame.height * width / frame.width))
  if (width === frame.width) {
    return { width, height, data: Uint8Array.from(frame.data, value => Math.round(value / 257)) }
  }
  using source = matFromArray(frame.height, frame.width, CV_16UC3, frame.data)
  using target = new Mat()
  resize(source, target, { width, height }, 0, 0, INTER_AREA)
  const data = Uint8Array.from(target.data16U, value => Math.round(value / 257))
  return { width, height, data }
}

/** Input channel order is BGRA, matching OpenCV; PNG viewers receive ordinary RGBA. */
export async function writeRgba(path: string, width: number, height: number, data: Uint16Array): Promise<void> {
  dimensions(width, height, data.length, 4)
  using image = matFromArray(height, width, CV_16UC4, data)
  const encoded = encodeImage('.png', image)
  await writeFile(path, encoded)
}

export async function writePreview(path: string, width: number, height: number, data: Uint8Array): Promise<void> {
  dimensions(width, height, data.length, 3)
  using image = matFromArray(height, width, CV_8UC3, data)
  const encoded = encodeImage('.png', image)
  await writeFile(path, encoded)
}

/** Lossless donor receipt: zero is unknown; other values are source frame index plus one. */
export async function writeDonorMap(path: string, width: number, height: number, donor: Int32Array): Promise<void> {
  dimensions(width, height, donor.length, 1)
  const values = new Uint16Array(donor.length)
  for (let p = 0; p < donor.length; p++) {
    if (!Number.isInteger(donor[p]) || donor[p] < -1 || donor[p] >= 65535) {
      throw new RangeError('Donor IDs must be -1 for unknown or a frame index from 0 through 65534')
    }
    values[p] = donor[p] + 1
  }
  using image = matFromArray(height, width, CV_16UC1, values)
  const encoded = encodeImage('.png', image)
  await writeFile(path, encoded)
}

/** FFmpeg is an optional preview encoder, not part of layer inference. */
export async function encodeVideo(
  path: string,
  frames: AsyncIterable<Uint8Array> | Iterable<Uint8Array>,
  width: number,
  height: number,
  fps: { numerator: number; denominator: number },
  expectedCount: number,
): Promise<void> {
  dimensions(width, height, width * height * 3, 3)
  if (width % 2 || height % 2) throw new RangeError('H.264 preview dimensions must be even')
  if (!Number.isSafeInteger(expectedCount) || expectedCount < 1
    || !Number.isSafeInteger(fps.numerator) || fps.numerator < 1
    || !Number.isSafeInteger(fps.denominator) || fps.denominator < 1) {
    throw new RangeError('Video count and rational frame rate must be positive integers')
  }
  const temporary = join(dirname(path), `${basename(path)}.${randomUUID()}.partial.mp4`)
  const child = spawn('ffmpeg', [
    '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
    '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', `${width}x${height}`,
    '-framerate', `${fps.numerator}/${fps.denominator}`, '-i', 'pipe:0', '-an',
    '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
    '-movflags', '+faststart', '-f', 'mp4', temporary,
  ], { stdio: ['pipe', 'ignore', 'pipe'] })
  let stderr = ''
  let spawnError: Error | undefined
  let inputError: Error | undefined
  child.stderr.on('data', (chunk: Buffer) => { stderr = (stderr + chunk.toString()).slice(-65_536) })
  child.stdin.on('error', (error: Error) => { inputError = error })
  const closed = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>(resolve => {
    child.on('error', (error: Error) => { spawnError = error })
    child.on('close', (code, signal) => { resolve({ code, signal }) })
  })
  try {
    let count = 0
    for await (const frame of frames) {
      dimensions(width, height, frame.length, 3)
      if (++count > expectedCount) throw new Error(`Video contains more than ${expectedCount} frames`)
      if (spawnError || inputError) throw spawnError ?? inputError
      // Awaiting each write callback bounds memory and preserves reusable frame buffers.
      await new Promise<void>((resolve, reject) => {
        child.stdin.write(frame, error => error ? reject(error) : resolve())
      })
    }
    if (count !== expectedCount) throw new Error(`Video requires ${expectedCount} frames, received ${count}`)
    child.stdin.end()
    const status = await closed
    if (spawnError || inputError || status.code !== 0) {
      throw new Error(`FFmpeg failed (${status.code ?? status.signal ?? 'spawn'}): ${stderr.trim() || spawnError?.message || inputError?.message || 'unknown error'}`)
    }
    await rename(temporary, path)
  } catch (error) {
    child.stdin.destroy()
    if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL')
    await closed
    await rm(temporary, { force: true })
    throw error
  }
}
