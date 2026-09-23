import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { promisify } from 'node:util'
import { before, test } from 'node:test'
import {
  CV_8UC1, CV_16UC3, CV_16U, IMREAD_UNCHANGED,
  decodeImage, encodeImage, initOpenCV, matFromArray,
} from '@banou/opencv-wasm'
import { analysisFrame, discoverFrames, encodeVideo, readFrame, readFrameSnapshot, writeDonorMap, writePreview, writeRgba } from '../src/io.ts'

before(async () => { await initOpenCV() })

async function temporary(run: (directory: string) => Promise<void>): Promise<void> {
  const directory = await mkdtemp(join(tmpdir(), 'cadence-io-'))
  try { await run(directory) } finally { await rm(directory, { recursive: true, force: true }) }
}

test('16-bit BGRA PNG preserves every source channel including hidden RGB', async () => {
  await temporary(async directory => {
    const path = join(directory, 'rgba.png')
    const pixels = new Uint16Array([1, 32769, 65534, 0, 12345, 23456, 34567, 45678])
    await writeRgba(path, 2, 1, pixels)
    using image = decodeImage(await readFile(path), IMREAD_UNCHANGED)
    assert.equal(image.depth(), CV_16U)
    assert.equal(image.channels(), 4)
    assert.equal(image.cols, 2)
    assert.equal(image.rows, 1)
    assert.deepEqual(image.data16U.slice(), pixels)
    await assert.rejects(readFrame(path), /three-channel/)
  })
})

test('donor maps encode exact 16-bit grayscale frame IDs with zero reserved for unknown', async () => {
  await temporary(async directory => {
    const path = join(directory, 'donors.png')
    const donors = new Int32Array([-1, 0, 65534, 9])
    await writeDonorMap(path, 2, 2, donors)
    using image = decodeImage(await readFile(path), IMREAD_UNCHANGED)
    assert.equal(image.depth(), CV_16U)
    assert.equal(image.channels(), 1)
    assert.equal(image.cols, 2)
    assert.equal(image.rows, 2)
    assert.deepEqual(image.data16U.slice(), new Uint16Array([0, 1, 65535, 10]))
    assert.deepEqual(donors, new Int32Array([-1, 0, 65534, 9]))
  })
})

test('invalid donor map dimensions and out-of-range IDs refuse before replacing files', async () => {
  await temporary(async directory => {
    const path = join(directory, 'donors.png')
    await writeFile(path, 'previous receipt')
    await assert.rejects(writeDonorMap(path, 2, 1, new Int32Array(1)), /dimensions/)
    for (const invalid of [-2, 65535, 2147483647]) {
      await assert.rejects(writeDonorMap(path, 1, 1, new Int32Array([invalid])), /Donor IDs/)
    }
    assert.equal(await readFile(path, 'utf8'), 'previous receipt')
  })
})

test('readFrame preserves 16-bit BGR and returns independent storage', async () => {
  await temporary(async directory => {
    const path = join(directory, 'source.png')
    const pixels = new Uint16Array([1, 32769, 65534, 12345, 23456, 34567])
    using source = matFromArray(1, 2, CV_16UC3, pixels)
    await writeFile(path, encodeImage('.png', source))
    const frame = await readFrame(path)
    assert.deepEqual(frame, { width: 2, height: 1, data: pixels })
    source.data16U.fill(0)
    assert.deepEqual(frame.data, pixels)
  })
})

test('source snapshots bind the exact encoded bytes and their decoded pixels', async () => {
  await temporary(async directory => {
    const path = join(directory, 'source.png')
    const pixels = new Uint16Array([11, 32769, 65434, 12345, 23456, 34567])
    using source = matFromArray(1, 2, CV_16UC3, pixels)
    const encoded = encodeImage('.png', source)
    await writeFile(path, encoded)
    const snapshot = await readFrameSnapshot(path)
    assert.equal(snapshot.sha256, createHash('sha256').update(encoded).digest('hex'))
    assert.deepEqual(snapshot.frame, { width: 2, height: 1, data: pixels })
    assert.deepEqual(await readFrame(path, snapshot.sha256), snapshot.frame)
  })
})

test('a changed source is rejected before decoding and cannot change captured pixels', async () => {
  await temporary(async directory => {
    const path = join(directory, 'source.png')
    const pixels = new Uint8Array([10, 20, 30])
    await writePreview(path, 1, 1, pixels)
    const snapshot = await readFrameSnapshot(path)
    await writePreview(path, 1, 1, new Uint8Array([40, 50, 60]))
    await assert.rejects(readFrame(path, snapshot.sha256), /Source frame changed.*SHA-256 mismatch/)
    assert.deepEqual(snapshot.frame.data, Uint16Array.from(pixels, value => value * 257))
    await writeFile(path, 'not a decodable image')
    await assert.rejects(readFrame(path, snapshot.sha256), /Source frame changed.*SHA-256 mismatch/)
  })
})

test('8-bit source conversion is exact and preview uses BGR channel order', async () => {
  await temporary(async directory => {
    const path = join(directory, 'source.png')
    const pixels = new Uint8Array([0, 10, 255, 127, 128, 129])
    await writePreview(path, 2, 1, pixels)
    const frame = await readFrame(path)
    assert.deepEqual(frame.data, Uint16Array.from(pixels, value => value * 257))
    assert.deepEqual(analysisFrame(frame, 100), { width: 2, height: 1, data: pixels })
  })
})

test('analysis resize averages at source precision without modifying the source', () => {
  const pixels = new Uint16Array([0, 0, 0, 65535, 65535, 65535, 0, 0, 0, 65535, 65535, 65535])
  const before = pixels.slice()
  const result = analysisFrame({ width: 2, height: 2, data: pixels }, 1)
  assert.deepEqual(result, { width: 1, height: 1, data: new Uint8Array([128, 128, 128]) })
  assert.deepEqual(pixels, before)
  assert.throws(() => analysisFrame({ width: 2, height: 2, data: pixels }, 0), /positive/)
})

test('invalid dimensions, channels and encoded bytes are rejected', async () => {
  await assert.rejects(writePreview('/unused.png', 0, 2, new Uint8Array()), /dimensions/)
  await assert.rejects(writeRgba('/unused.png', 2, 2, new Uint16Array(15)), /dimensions/)
  assert.throws(() => analysisFrame({ width: 2, height: 2, data: new Uint16Array(1) }, 1), /dimensions/)
  await temporary(async directory => {
    const path = join(directory, 'invalid.png')
    await writeFile(path, 'not an image')
    await assert.rejects(readFrame(path), /decode/)
    using gray = matFromArray(1, 1, CV_8UC1, [100])
    await writeFile(path, encodeImage('.png', gray))
    await assert.rejects(readFrame(path), /three-channel/)
  })
})

test('frame discovery sorts numerically and ignores unrelated files', async () => {
  await temporary(async directory => {
    for (const name of ['f2.png', 'f10.png', 'f0.png', 'f1.png', ...Array.from({ length: 7 }, (_, i) => `f${i + 3}.png`), 'README.md']) {
      await writeFile(join(directory, name), '')
    }
    assert.deepEqual((await discoverFrames(directory)).map(path => basename(path)), Array.from({ length: 11 }, (_, i) => `f${i}.png`))
  })
})

test('frame discovery refuses gaps, aliases, malformed names and one-frame shots', async () => {
  for (const names of [['f00000.png'], ['f00001.png', 'f00002.png'], ['f00000.png', 'f00002.png'], ['f0.png', 'f00000.png'], ['f00000.png', 'frame.png']]) {
    await temporary(async directory => {
      for (const name of names) await writeFile(join(directory, name), '')
      await assert.rejects(discoverFrames(directory), /requires|contiguous|Invalid frame/)
    })
  }
})

test('video preview preserves frame count and rational clock', async () => {
  await temporary(async directory => {
    const path = join(directory, 'preview.mp4')
    const frames = [new Uint8Array(16 * 16 * 3).fill(30), new Uint8Array(16 * 16 * 3).fill(200)]
    await encodeVideo(path, frames, 16, 16, { numerator: 24000, denominator: 1001 }, 2)
    const { stdout } = await promisify(execFile)('ffprobe', [
      '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
      'stream=width,height,nb_read_frames,r_frame_rate', '-of', 'json', path,
    ])
    assert.deepEqual(JSON.parse(stdout).streams[0], { width: 16, height: 16, r_frame_rate: '24000/1001', nb_read_frames: '2' })
    assert.deepEqual(await readdir(directory), ['preview.mp4'])
  })
})

test('video input errors leave existing results intact and clean temporary files', async () => {
  await temporary(async directory => {
    const path = join(directory, 'preview.mp4')
    await writeFile(path, 'existing result')
    const valid = new Uint8Array(16 * 16 * 3)
    for (const [frames, count] of [[[valid], 2], [[valid, valid], 1], [[new Uint8Array(1)], 1]] as const) {
      await assert.rejects(encodeVideo(path, frames, 16, 16, { numerator: 24, denominator: 1 }, count), /frames|dimensions/)
      assert.equal(await readFile(path, 'utf8'), 'existing result')
      assert.deepEqual(await readdir(directory), ['preview.mp4'])
    }
  })
})

test('failed video producers are reaped without publishing partial output', async () => {
  await temporary(async directory => {
    async function* frames() {
      yield new Uint8Array(16 * 16 * 3)
      throw new Error('producer failed')
    }
    await assert.rejects(encodeVideo(join(directory, 'preview.mp4'), frames(), 16, 16, { numerator: 24, denominator: 1 }, 2), /producer failed/)
    assert.deepEqual(await readdir(directory), [])
  })
})

test('video rejects unsupported dimensions and clocks before starting FFmpeg', async () => {
  const frame = new Uint8Array(16 * 16 * 3)
  await assert.rejects(encodeVideo('/unused.mp4', [frame], 15, 16, { numerator: 24, denominator: 1 }, 1), /even/)
  await assert.rejects(encodeVideo('/unused.mp4', [frame], 16, 16, { numerator: 24, denominator: 0 }, 1), /positive/)
  await assert.rejects(encodeVideo('/unused.mp4', [frame], 16, 16, { numerator: 24, denominator: 1 }, 0), /positive/)
})

test('FFmpeg nonzero exit is reported and leaves no partial output', async () => {
  await temporary(async directory => {
    const path = join(directory, 'absent', 'preview.mp4')
    await assert.rejects(encodeVideo(path, [new Uint8Array(16 * 16 * 3)], 16, 16, { numerator: 24, denominator: 1 }, 1), /FFmpeg failed|EPIPE/)
    assert.deepEqual(await readdir(directory), [])
  })
})

test('missing FFmpeg rejects cleanly and reaps the failed spawn', async () => {
  await temporary(async directory => {
    const previousPath = process.env.PATH
    try {
      process.env.PATH = directory
      await assert.rejects(encodeVideo(join(directory, 'preview.mp4'), [new Uint8Array(16 * 16 * 3)], 16, 16, { numerator: 24, denominator: 1 }, 1), /ENOENT|EPIPE|destroyed/)
      assert.deepEqual(await readdir(directory), [])
    } finally {
      if (previousPath === undefined) delete process.env.PATH
      else process.env.PATH = previousPath
    }
  })
})
