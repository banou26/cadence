import { bind, open, pipeline, scoped, storage } from '../src/device.ts'
import { f32, H, W, WHITE } from '../src/host.ts'
import { scout } from '../src/scout/index.ts'
import { seedsRow } from './scout.ts'
import lumaExternalWgsl from './luma-external.wgsl?raw'
import lumaWgsl from './luma.wgsl?raw'

// The owed measurement (spec 2.2, P6): the luma a tab really gets from the reference episode on this machine. Every
// frame decoded by WebCodecs in one pass from the first (hardware HEVC Main 10, the only way Chrome takes it: the probe),
// brought onto the default adapter as 8 bit RGB converted with BT.601, BT.601's luma row taken on the card and rounded to
// half precision on the host (ties to even, as tracks._levels stores luma). The frames of the shots in `store` are
// posted to the dev server (results/luma/<shot>/<k>.f16) for the reference's first stage to read; the seed-free scout
// runs on every shot of 4 to 360 frames. `way` names the way in: `copy16` copyExternalImageToTexture into rgba16float,
// `copy32` the same into rgba32float, `external` importExternalTexture read in place, `host` VideoFrame.copyTo as RGBA
// then writeTexture into rgba8unorm. Here the first three leak about 10 MB of the card and 4 file descriptors a frame in
// the GPU process until it loses the device (2026-11-24, about 2000 frames); `host` holds steady.

type Shot = { shot: number, first: number, n: number }
type Unit = { offset: number, size: number, key: boolean, n: number }

const post = async (name: string, body: Uint16Array | string) => {
  const response = await fetch(`/out/${name}`, { method: 'POST', body: body as BodyInit })
  if (!response.ok) throw new Error(`/out/${name}: ${response.status}`)
}

// The bytes of an elementary stream as they arrive, taken unit by unit in order: never the whole stream in memory.
const streamed = async (url: string) => {
  const response = await fetch(url)
  if (!response.ok || !response.body) throw new Error(`${url}: ${response.status}`)
  const reader = response.body.getReader()
  let held = new Uint8Array(0)
  let start = 0
  return async (offset: number, size: number) => {
    while (offset + size > start + held.length) {
      const { done, value } = await reader.read()
      if (done) throw new Error(`${url} ended at ${start + held.length}, unit at ${offset} + ${size}`)
      const next = new Uint8Array(held.length + value.length)
      next.set(held)
      next.set(value, held.length)
      const drop = Math.min(next.length, Math.max(0, offset - start))
      held = next.subarray(drop)
      start += drop
    }
    // EncodedVideoChunk copies its data
    return held.subarray(offset - start, offset - start + size)
  }
}

type Way = 'copy16' | 'copy32' | 'external' | 'host'

export const tabLuma = async (clipName: string, shots: Shot[], store: number[], label: string, way: Way = 'copy16', seeds = false) => {
  const g = await open('default')
  const { device } = g
  const s = await scout(g)
  const constants = { GAIN: f32(WHITE / 65535) }
  const pipe = await pipeline(device, 'luma', way === 'external' ? lumaExternalWgsl : lumaWgsl, constants)
  const format: GPUTextureFormat = way === 'copy32' ? 'rgba32float' : way === 'host' ? 'rgba8unorm' : 'rgba16float'
  const texture = device.createTexture({ size: [W, H], format, usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT })
  const out = storage(device, W * H * 4)
  const staging = device.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const group = way === 'external' ? undefined : bind(device, pipe, [texture.createView(), out])
  const rgba = new Uint8Array(W * H * 4)
  const index = await (await fetch(`/golden/clips/${clipName}.json`)).json() as { stream: Record<string, string | number>, units: Unit[] }
  const take = await streamed(`/golden/clips/${clipName}.es`)
  const kept = new Set(store)
  const last = shots.at(-1)!
  const shotOf = new Int32Array(last.first + last.n).fill(-1)
  shots.forEach((sh, i) => shotOf.fill(i, sh.first, sh.first + sh.n))
  const scouted = (sh: Shot) => sh.n >= 4 && sh.n <= 360
  const converted = (sh: Shot) => scouted(sh) || kept.has(sh.shot)

  const rows: Record<string, unknown>[] = []
  const errors: string[] = []
  const kinds = new Map<string, number>()
  let frames: GPUBuffer[] = []
  let k = 0
  let expected = 0
  let outOfOrder = 0
  let decoded = 0
  let convertMs = 0
  let stored = 0
  const t0 = performance.now()

  const finish = async (sh: Shot) => {
    const r = scouted(sh) ? await s.run(frames, undefined, { seeds }) : await s.run(Array.from({ length: sh.n }, () => out))
    for (const f of frames) f.destroy()
    frames = []
    const row = {
      shot: sh.shot, n: sh.n, verdict: r.verdict, wall: r.ms.wall, longestSubmit: r.longestSubmit, submits: r.submits, awaited: r.awaited,
      stillTau: r.still?.tau, stillLows: r.still?.lows, stillCounts: r.still?.counts, picks: r.picks, m4: r.m4, free: r.free,
      stride: r.stride ?? r.bound?.stride, B: r.bound?.counts, Bmean: r.bound?.mean, longestGpu: r.longestGpu, ...seedsRow(r),
    }
    rows.push(row)
    await post(`${label}/scout-${sh.shot}.json`, JSON.stringify(row))
  }

  const onFrame = async (frame: VideoFrame) => {
    const n = frame.timestamp
    if (n !== expected) outOfOrder++
    expected = n + 1
    decoded++
    const key = JSON.stringify({ format: frame.format, colorSpace: frame.colorSpace.toJSON(), w: frame.displayWidth, h: frame.displayHeight })
    kinds.set(key, (kinds.get(key) ?? 0) + 1)
    const i = shotOf[n] ?? -1
    const sh = shots[i]
    if (!sh) return
    if (converted(sh)) {
      const c0 = performance.now()
      const bits = await scoped(device, 'luma', async () => {
        if (way === 'host') {
          await frame.copyTo(rgba, { format: 'RGBA', colorSpace: 'srgb' } as VideoFrameCopyToOptions)
          device.queue.writeTexture({ texture }, rgba, { bytesPerRow: W * 4 }, [W, H])
        } else if (way !== 'external') {
          device.queue.copyExternalImageToTexture({ source: frame }, { texture }, [W, H])
        }
        const encoder = device.createCommandEncoder()
        const pass = encoder.beginComputePass()
        pass.setPipeline(pipe)
        pass.setBindGroup(0, group ?? bind(device, pipe, [device.importExternalTexture({ source: frame }), out]))
        pass.dispatchWorkgroups(W / 16, Math.ceil(H / 16))
        pass.end()
        encoder.copyBufferToBuffer(out, 0, staging, 0, W * H * 4)
        device.queue.submit([encoder.finish()])
        await staging.mapAsync(GPUMapMode.READ)
        const half = new Float16Array(new Float32Array(staging.getMappedRange()))
        staging.unmap()
        return new Uint16Array(half.buffer)
      })
      convertMs += performance.now() - c0
      if (scouted(sh)) frames.push(storage(device, bits))
      if (kept.has(sh.shot)) {
        await post(`luma/${sh.shot}/${k}.f16`, bits)
        stored++
      }
    }
    k++
    if (k === sh.n) {
      await finish(sh)
      k = 0
    }
  }

  // At most 8 chunks wait in the decoder and 4 frames in the queue, so the hardware decoder's pictures are never held.
  const queue: VideoFrame[] = []
  let waiters: (() => void)[] = []
  const poke = () => { const woken = waiters; waiters = []; for (const wake of woken) wake() }
  const waitForPoke = () => new Promise<void>((resolve) => { waiters.push(resolve) })
  const decoder = new VideoDecoder({
    output: (frame) => { queue.push(frame); poke() },
    error: (error) => { errors.push(`${error.name}: ${error.message}`); poke() },
  })
  decoder.addEventListener('dequeue', poke)
  decoder.configure({ codec: 'hev1.2.4.L120.B0', hardwareAcceleration: 'prefer-hardware', codedWidth: Number(index.stream.width), codedHeight: Number(index.stream.height) })
  let flushed = false
  let failure: unknown
  const consumer = (async () => {
    while (true) {
      const frame = queue.shift()
      if (frame) {
        try {
          await onFrame(frame)
        } catch (error) {
          failure ??= error
        } finally {
          frame.close()
        }
        poke()
        if (failure) return
        continue
      }
      if (flushed || errors.length) return
      await waitForPoke()
    }
  })()
  for (const unit of index.units) {
    while ((decoder.decodeQueueSize >= 8 || queue.length >= 4) && !errors.length && !failure) await waitForPoke()
    if (errors.length || failure || decoder.state === 'closed' || rows.length === shots.length) break
    decoder.decode(new EncodedVideoChunk({ type: unit.key ? 'key' : 'delta', timestamp: unit.n, data: await take(unit.offset, unit.size) }))
  }
  if (!errors.length && !failure && decoder.state === 'configured') await decoder.flush().catch((e: Error) => errors.push(`flush ${e.name}: ${e.message}`))
  flushed = true
  poke()
  await consumer
  if (decoder.state !== 'closed') decoder.close()
  for (const frame of queue) frame.close()
  for (const f of frames) f.destroy()
  for (const b of [out, staging]) b.destroy()
  texture.destroy()
  if (failure) throw failure
  return {
    info: g.info, way, units: index.units.length, decoded, outOfOrder, errors, kinds: [...kinds].map(([key, count]) => ({ ...JSON.parse(key), count })),
    stored, convertMs, seconds: (performance.now() - t0) / 1000, rows, uncaptured: [...g.uncaptured],
  }
}
