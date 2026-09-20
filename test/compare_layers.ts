/** Compare saved layer candidates against original frames, before display quantization. */
import { readFileSync, writeFileSync, mkdirSync, readdirSync, lstatSync, renameSync, rmSync } from 'node:fs'
import { basename, dirname, extname, isAbsolute, join, resolve } from 'node:path'
import { spawn, spawnSync } from 'node:child_process'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import { randomUUID } from 'node:crypto'
import { parseArgs } from 'node:util'
import { cv, type Raster, raster, mapImage, unary, toMat, fromMat, writeImage, isMain } from './wasm.ts'
import { type Scene, statePaths } from './layer_files.ts'
import { resultDirectory, realPath } from './result_paths.ts'
import { requireValue, integer, picture, digest, verify, reviewOutputs, imageCache } from './io.ts'
import { readPlate, samplePlate, overState, checkerboard } from './plate_alpha.ts'
import { roundEven } from './playground.ts'
export { requireValue, digest, verify, reviewOutputs }

/** Verified scene files, per-frame placements and their immutable byte bindings. */
export interface Manifest { scene: Scene; path: string; plate: string; states: string[]; placements: Map<number, [string, number, number][]>; bindings: Record<string, string> }
/** Parse and validate a saved scene, including camera geometry, drawing roster and placements. */
export function manifest(directory: string, name = 'layers.json'): Manifest {
  directory = realPath(directory)
  requireValue(!isAbsolute(name) && basename(name) === name && extname(name) === '.json', 'Manifest must be a local JSON filename')
  const path = join(directory, name)
  requireValue(!lstatSync(path).isSymbolicLink() && dirname(realPath(path)) === directory, 'Manifest must be inside its layer directory without symlinks')
  const scene = JSON.parse(readFileSync(path, 'utf8')) as Scene, count = integer(scene.frames, 1)
  requireValue(Array.isArray(scene.size) && scene.size.length === 2, 'Invalid screen size'); scene.size.forEach(v => integer(v, 1))
  requireValue(Array.isArray(scene.plate.at) && scene.plate.at.length === count && scene.plate.at.every(m => Array.isArray(m) && m.length === 2 && m.every(Number.isFinite)), 'Invalid camera poses')
  const plate = realPath(join(directory, scene.plate.file))
  requireValue(!isAbsolute(scene.plate.file) && dirname(plate) === directory, 'Plate must be inside its layer directory')
  const bindings: Record<string, string> = { [path]: digest(path), [plate]: digest(plate) }, states: string[] = [], placements = new Map<number, [string, number, number][]>(), ids = new Set<number>()
  for (const layer of scene.layers) {
    const id = integer(layer.layer, 1); requireValue(!ids.has(id), 'Duplicate layer ID'); ids.add(id)
    const files = statePaths(directory, layer), used = new Set<number>(); states.push(...files)
    for (const item of layer.placements) {
      const frame = integer(item.frame, 0), state = integer(item.state, 0)
      requireValue(frame < count && state < files.length && !used.has(frame), 'Invalid placement association'); used.add(frame)
      const entries = placements.get(frame) ?? []; entries.push([files[state], integer(item.x), integer(item.y)]); placements.set(frame, entries)
    }
  }
  states.forEach(state => { bindings[state] = digest(state) })
  return { scene, path, plate, states, placements, bindings }
}
/** Alpha-aware before/after error populations; absent observations are represented by null statistics. */
export type Metrics = Record<string, number | null>
/** Measure common coverage and newly observed pixels separately, using strict error thresholds. */
export function metrics(original: Raster, before: Raster, after: Raster, beforeOpacity?: Raster, afterOpacity?: Raster): Metrics {
  const images = [original, before, after], size = original.rows * original.cols
  requireValue(images.every(a => a.rows === original.rows && a.cols === original.cols && a.channels === 3 && a.data.every(Number.isFinite)), 'Finite matching BGR arrays required')
  for (const alpha of [beforeOpacity, afterOpacity]) if (alpha) requireValue(alpha.rows === original.rows && alpha.cols === original.cols && alpha.channels === 1 && alpha.data.every(v => Number.isFinite(v) && v >= 0 && v <= 1), 'Valid matching opacity arrays required')
  const row: Metrics = { pixels: size, compared_pixels: 0, before_unknown_pixels: 0, after_unknown_pixels: 0, newly_unknown_pixels: 0, newly_observed_pixels: 0, changed_composite_pixels: 0,
    before_error_sum: 0, after_error_sum: 0, before_mean_max_channel_error: null, after_mean_max_channel_error: null, before_max_error: null, after_max_error: null,
    maximum_error_increase: null, newly_observed_error_sum: null, newly_observed_mean_max_channel_error: null, newly_observed_max_error: null, positive_error_increase_sum: 0 }
  for (const limit of [10, 30]) for (const prefix of ['before_over', 'after_over', 'new_bad_over', 'healed_over', 'newly_observed_over']) row[`${prefix}${limit}`] = 0
  for (let i = 0; i < size; i++) {
    const ba = beforeOpacity?.data[i] ?? 1, aa = afterOpacity?.data[i] ?? 1, knownB = ba === 1, knownA = aa === 1
    row.before_unknown_pixels! += Number(!knownB); row.after_unknown_pixels! += Number(!knownA)
    row.newly_unknown_pixels! += Number(knownB && !knownA); row.newly_observed_pixels! += Number(!knownB && knownA)
    let oldError = 0, newError = 0, changed = ba !== aa
    for (let c = 0; c < 3; c++) {
      const j = i * 3 + c; oldError = Math.max(oldError, Math.abs(Math.fround(before.data[j] - original.data[j]))); newError = Math.max(newError, Math.abs(Math.fround(after.data[j] - original.data[j]))); changed ||= before.data[j] !== after.data[j]
    }
    row.changed_composite_pixels! += Number(changed)
    if (knownB && knownA) {
      row.compared_pixels!++; row.before_error_sum! += oldError; row.after_error_sum! += newError
      row.before_max_error = Math.max(row.before_max_error ?? -Infinity, oldError); row.after_max_error = Math.max(row.after_max_error ?? -Infinity, newError)
      const increase = Math.fround(newError - oldError)
      row.maximum_error_increase = Math.max(row.maximum_error_increase ?? -Infinity, increase); row.positive_error_increase_sum! += Math.max(increase, 0)
      for (const limit of [10, 30]) { const a = oldError > limit, b = newError > limit; row[`before_over${limit}`]! += Number(a); row[`after_over${limit}`]! += Number(b); row[`new_bad_over${limit}`]! += Number(!a && b); row[`healed_over${limit}`]! += Number(a && !b) }
    } else if (!knownB && knownA) {
      row.newly_observed_error_sum = (row.newly_observed_error_sum ?? 0) + newError; row.newly_observed_max_error = Math.max(row.newly_observed_max_error ?? -Infinity, newError)
      for (const limit of [10, 30]) row[`newly_observed_over${limit}`]! += Number(newError > limit)
    }
  }
  if (row.compared_pixels) { row.before_mean_max_channel_error = row.before_error_sum! / row.compared_pixels; row.after_mean_max_channel_error = row.after_error_sum! / row.compared_pixels }
  if (row.newly_observed_pixels) row.newly_observed_mean_max_channel_error = row.newly_observed_error_sum! / row.newly_observed_pixels
  return row
}
/** Copy an image onto another matching-channel canvas at an in-bounds position. */
export function paste(destination: Raster, source: Raster, x: number, y: number): void {
  requireValue(destination.channels === source.channels && x >= 0 && y >= 0 && x + source.cols <= destination.cols && y + source.rows <= destination.rows, 'Paste exceeds canvas')
  for (let row = 0; row < source.rows; row++) destination.data.set(source.data.subarray(row * source.cols * source.channels, (row + 1) * source.cols * source.channels), ((row + y) * destination.cols + x) * destination.channels)
}
/** Label and resize comparison panels to an 8-bit viewing image, preserving source aspect ratio. */
export function comparisonFrame(images: Raster[], panelWidth = 640, options: { exactHeight?: number; labels?: string[] } = {}): Raster<Uint8Array> {
  const labels = options.labels ?? ['ORIGINAL', 'REFERENCE LAYERS', 'FILLED PLATE (GUESS)'], height = options.exactHeight ?? Math.max(2, 2 * roundEven(images[0].rows * panelWidth / images[0].cols / 2))
  requireValue(images.length === labels.length, 'Image/label count differs')
  const output = raster(height + 32, panelWidth * images.length, 3, Uint8Array); output.data.fill(24)
  images.forEach((image, column) => {
    const resized = unary(image, (src, dst) => cv.resize(src, dst, { width: panelWidth, height }, 0, 0, cv.INTER_AREA))
    paste(output, mapImage(resized, Uint8Array, v => Math.max(0, Math.min(255, roundEven(v)))), column * panelWidth, 32)
  })
  using native = toMat(output)
  labels.forEach((label, column) => {
    if (panelWidth < 32) return
    const width = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 1, 1).value.width
    cv.putText(native, label, { x: column * panelWidth + 6, y: 23 }, cv.FONT_HERSHEY_SIMPLEX, Math.min(.6, (panelWidth - 12) / width), [240, 240, 240, 0], 1, cv.LINE_AA)
  })
  return fromMat(native) as Raster<Uint8Array>
}
/** Encode BGR frames at source 24fps, then verify the actual decoded frame clock with ffprobe. */
export async function encode(path: string, frames: Iterable<Raster> | AsyncIterable<Raster>, shape: [number, number, number], count: number): Promise<Record<string, unknown>> {
  const staging = join(dirname(path), `.${basename(path, extname(path))}-${randomUUID()}${extname(path)}`)
  const command = ['-v', 'error', '-nostdin', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', `${shape[1]}x${shape[0]}`, '-r', '24', '-i', '-', '-an', '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-tune', 'fastdecode', '-pix_fmt', 'yuv420p', '-bf', '0', '-threads', '1', '-movflags', '+faststart', '-video_track_timescale', '24', staging]
  const child = spawn('ffmpeg', command, { stdio: ['pipe', 'ignore', 'pipe'] }), errors: Buffer[] = []; let written = 0
  child.stderr.on('data', (data: Buffer) => errors.push(data))
  const completion = new Promise<number | null>((resolve, reject) => { child.once('error', reject); child.once('close', resolve) })
  // Attach the handler before streaming: a missing executable must not become an unhandled rejection.
  completion.catch(() => {})
  async function* bytes() {
    for await (const image of frames) {
      requireValue(image.data instanceof Uint8Array && image.rows === shape[0] && image.cols === shape[1] && image.channels === 3 && written < count, 'Invalid encoded frame')
      written++; yield Buffer.from(image.data.buffer, image.data.byteOffset, image.data.byteLength)
    }
  }
  try {
    await pipeline(Readable.from(bytes()), child.stdin)
    requireValue(await completion === 0, `ffmpeg failed: ${Buffer.concat(errors).toString()}`); requireValue(written === count, 'Incomplete comparison frame sequence')
    const probe = spawnSync('ffprobe', ['-v', 'error', '-count_frames', '-show_entries', 'stream=codec_type,codec_name,width,height,pix_fmt,avg_frame_rate,time_base,duration_ts,nb_read_frames:frame=best_effort_timestamp', '-of', 'json', staging], { encoding: 'utf8', timeout: 120_000, maxBuffer: 16 * 1024 * 1024 })
    requireValue(probe.status === 0, `ffprobe failed: ${probe.stderr}`)
    const data = JSON.parse(probe.stdout) as { streams: { codec_type: string; codec_name: string; width: number; height: number; pix_fmt: string; avg_frame_rate: string; time_base: string; duration_ts: number; nb_read_frames: string }[]; frames: { best_effort_timestamp: number }[] }
    requireValue(data.streams.length === 1, 'One video stream required')
    const stream = data.streams[0], [num, den] = stream.time_base.split('/').map(Number), [rateNum, rateDen] = stream.avg_frame_rate.split('/').map(Number)
    requireValue(stream.codec_type === 'video' && stream.codec_name === 'h264' && stream.pix_fmt === 'yuv420p' && stream.width === shape[1] && stream.height === shape[0] && Number(stream.nb_read_frames) === count && rateNum === 24 * rateDen && stream.duration_ts * num * 24 === count * den && data.frames.length === count && data.frames.every((f, i) => f.best_effort_timestamp * num * 24 === i * den), 'Comparison codec/dimensions/full 24fps clock differs')
    renameSync(staging, path)
    return { path, frames: count, fps: 24, width: shape[1], height: shape[0], duration_seconds: count / 24, codec: 'h264', clock_verified: true, command: ['ffmpeg', ...command] }
  } finally { if (child.exitCode === null) child.kill('SIGTERM'); rmSync(staging, { force: true }) }
}
/** Render a before/after comparison without modifying source manifests or artwork. */
export async function runComparison(shot: string, beforePath: string, afterPath: string, options: { output?: string; panelWidth?: number; afterLabel?: string; allowArtworkChanges?: boolean; hideBaseline?: boolean } = {}): Promise<Record<string, unknown>> {
  shot = realPath(shot)
  const a = manifest(dirname(beforePath), basename(beforePath)), b = manifest(dirname(afterPath), basename(afterPath)), output = resultDirectory(dirname(afterPath), options.output)
  const panelWidth = options.panelWidth ?? 640, labels = ['ORIGINAL', 'REFERENCE LAYERS', options.afterLabel ?? 'WASM LAYERS']
  requireValue(Number.isInteger(panelWidth) && panelWidth >= 64 && panelWidth % 2 === 0, 'Even panel width >=64 required')
  requireValue(a.scene.shot === b.scene.shot && a.scene.shot === basename(shot) && a.scene.frames === b.scene.frames && JSON.stringify(a.scene.size) === JSON.stringify(b.scene.size), 'Shot, frame count and screen size must match')
  if (!options.allowArtworkChanges) {
    const normalize = (scene: Scene) => ({ ...scene, plate: { ...scene.plate, file: '<plate>' }, layers: scene.layers.map(({ files, ...layer }) => layer) })
    requireValue(JSON.stringify(normalize(a.scene)) === JSON.stringify(normalize(b.scene)) && a.states.length === b.states.length && a.states.every((p, i) => a.bindings[p] === b.bindings[b.states[i]]), 'Only the plate may differ; artwork or placements changed')
  }
  const count = a.scene.frames, [width, height] = a.scene.size, sources = readdirSync(shot).filter(n => /^f.*\.png$/.test(n)).sort()
  requireValue(sources.length === count && sources.every((name, i) => name === `f${String(i).padStart(5, '0')}.png`), 'Original frame roster differs')
  const bindings = { ...a.bindings, ...b.bindings, ...Object.fromEntries(sources.map(name => [join(shot, name), digest(join(shot, name))])) }
  const files = reviewOutputs(output, ['wasm-comparison.mp4', 'wasm-comparison-report.json', 'wasm-worst-new-damage.png', 'wasm-plate-before-after.png'], Object.keys(bindings))
  mkdirSync(output, { recursive: true })
  const plates = [readPlate(a.plate), readPlate(b.plate)], stateImage = imageCache(16), rows: Metrics[] = [], totals: Metrics = {}, outputs: Record<string, string> = {}
  let worst: { frame: number; rank: number[]; path: string } | undefined
  const overview = comparisonFrame(plates.map(p => checkerboard(p.color, p.alpha)), 1280, { labels: ['REFERENCE PLATE', labels[2]] })
  writeImage(files['wasm-plate-before-after.png'], overview); outputs[files['wasm-plate-before-after.png']] = digest(files['wasm-plate-before-after.png'])
  const videoLabels = options.hideBaseline ?? true ? [labels[0], labels[2]] : labels
  function* frames() {
    for (let i = 0; i < count; i++) {
      const original = mapImage(picture(join(shot, sources[i]), 3), Float32Array, v => v / 257)
      const composites = [a, b].map((pack, k) => {
        const sampled = samplePlate(plates[k].color, plates[k].alpha, ...pack.scene.plate.at[i], height, width)
        for (const [state, x, y] of pack.placements.get(i) ?? []) overState(sampled.color, sampled.alpha, stateImage(state), x, y)
        return sampled
      })
      const row = metrics(original, composites[0].color, composites[1].color, composites[0].alpha, composites[1].alpha)
      rows.push({ frame: i, ...row })
      for (const [key, value] of Object.entries(row)) {
        if (key.includes('_mean_')) continue
        if (key.endsWith('max_error') || key === 'maximum_error_increase') totals[key] = value === null ? totals[key] ?? null : Math.max(totals[key] ?? -Infinity, value)
        else totals[key] = value === null ? totals[key] ?? null : (totals[key] ?? 0) + value
      }
      const images = [original, ...composites.map(c => checkerboard(c.color, c.alpha))], rank = [row.new_bad_over30!, row.new_bad_over10!, row.positive_error_increase_sum!]
      const better = !worst || rank.some((v, k) => v > worst!.rank[k] && rank.slice(0, k).every((a, j) => a === worst!.rank[j]))
      if (better) { writeImage(files['wasm-worst-new-damage.png'], comparisonFrame(images, width, { exactHeight: height, labels })); worst = { frame: i, rank, path: files['wasm-worst-new-damage.png'] } }
      if ((i + 1) % 20 === 0) console.log(`Compared ${i + 1}/${count}`)
      yield comparisonFrame(videoLabels.length === 2 ? [images[0], images[2]] : images, panelWidth, { labels: videoLabels })
    }
  }
  const movie = await encode(files['wasm-comparison.mp4'], frames(), [Math.max(2, 2 * roundEven(height * panelWidth / width / 2)) + 32, panelWidth * videoLabels.length, 3], count)
  verify(bindings)
  for (const arm of ['before', 'after']) totals[`${arm}_mean_max_channel_error`] = totals.compared_pixels ? totals[`${arm}_error_sum`]! / totals.compared_pixels : null
  totals.newly_observed_mean_max_channel_error = totals.newly_observed_pixels ? totals.newly_observed_error_sum! / totals.newly_observed_pixels : null
  for (const path of [files['wasm-comparison.mp4'], files['wasm-worst-new-damage.png']]) outputs[path] = digest(path)
  const report = { status: 'complete_wasm_layer_comparison', shot: a.scene.shot, frame_count: count, before_manifest: a.path, after_manifest: b.path, frames: rows, totals, movie, worst_new_damage: worst, input_bindings: bindings, output_bindings: outputs, labels, video_labels: videoLabels,
    scope: { retimed: false, fps: 24, artifact_free_claim: false, metric_population: 'both opacities exactly 1; newly observed errors separate', media: '8-bit display PNG and lossy H.264; metrics precede display quantization' }, runtime: { opencv: cv.getVersionString(), engine: 'WebAssembly' } }
  writeFileSync(files['wasm-comparison-report.json'], JSON.stringify(report, null, 2) + '\n')
  return report
}
if (isMain(import.meta.url)) {
  const { values } = parseArgs({ options: { shot: { type: 'string' }, before: { type: 'string' }, after: { type: 'string' }, out: { type: 'string' }, 'panel-width': { type: 'string' }, 'allow-artwork-changes': { type: 'boolean' }, 'show-baseline': { type: 'boolean' } } })
  requireValue(values.shot && values.after, '--shot and --after manifest are required')
  await runComparison(values.shot, values.before ?? values.after, values.after, { output: values.out, panelWidth: Number(values['panel-width'] ?? 640), allowArtworkChanges: values['allow-artwork-changes'], hideBaseline: !values['show-baseline'] })
}
