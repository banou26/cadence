import {
  BORDER_CONSTANT, BORDER_REPLICATE, CC_STAT_AREA, CC_STAT_HEIGHT, CC_STAT_LEFT, CC_STAT_TOP, CC_STAT_WIDTH, CV_32FC3, CV_32FC4, CV_64FC1, CV_8UC1, INTER_CUBIC, INTER_NEAREST,
  MORPH_CLOSE, MORPH_ELLIPSE, MORPH_RECT, WARP_INVERSE_MAP,
  Mat, connectedComponentsWithStats, dilate, getStructuringElement, matFromArray, morphologyEx, warpAffine,
} from '@banou/opencv-wasm'
import type { Behind } from './pixel-cels.ts'
import { explainingMotions } from './pixel-change.ts'
import { cameraPath, frameOffset, worldAtlas, type CameraPath, type WorldAtlas } from './pixel-drawings.ts'
import { pixelLuma, type PixelFrame, type Translation } from './pixel-frame.ts'
import { motionTracks, unpackMask, type MeasuredCamera, type PixelFrameSource, type SceneSilhouettes, type StageProgress } from './pixel-layers.ts'
import { addDrift, addLumaSamples, addPlateSamples, finishPlate, measureDrift, medianReference, mergeLumaSamples, mergePlateStatistics, plateLumaSamples, plateReference, plateStatistics, renderPlate, type LayerPlate, type PlateDrift, type PlateLumaSamples, type PlateReference, type PlateStatistics } from './pixel-plate.ts'
import { shareDeep, splitRange, type FramePool } from './pixel-share.ts'

/**
 * A held painting that slides with its own rigid motion over the camera's plate, such as a parallax
 * forest. Its path maps like the camera's: frame pixel (x, y) shows layer point (x - dx, y - dy).
 */
export type RigidLayer = {
  path: CameraPath
  atlas: WorldAtlas
  /** Pairs where the layer's own motion was measured. */
  measured: number
  /** Median speed of the layer in pixels per frame: in a pan the slower plane is the farther one. */
  depth: number
  /** The camera's own plane, when planes lie behind it and it needs a cover of its own. */
  camera?: true
  /**
   * The farthest plane when planes lie behind the camera's own plane. It is never measured: cover and
   * decided are all ones, and it paints wherever no nearer plane does.
   */
  backdrop?: true
  /** Frames between the two frames of the cover tests, one entry per displacement. */
  baselines: number[]
  /** Per atlas pixel: tests where only this layer's motion explains it, only the camera's, both, and all tests. */
  own: Uint16Array; back: Uint16Array; both: Uint16Array; tested: Uint16Array
  /** 1 where the layer paints. */
  cover: Uint8Array
  /** Straight alpha and premultiplied color on the cover's rim, where the layer mixes with what is behind it. */
  matte?: RigidMatte
  /** 1 where enough tests measured the pixel to decide; elsewhere nobody knows which layer shows. */
  decided: Uint8Array
  plate?: LayerPlate
}

export type RigidOptions = {
  /**
   * Relative displacements the cover tests span: smooth scenery repeats over a few pixels, not over these.
   * The longer one decides flat paint over scenery that only changes slowly.
   */
  displacements?: number[]
  /** Test every this many frames, per displacement. */
  strides?: number[]
  /** Paint needs this many tests where only the layer's motion explains it. */
  minimumOwn?: number
  /** Paint tolerates this many camera-only tests per layer-only test, from drawings held in front of it. */
  occlusion?: number
  /**
   * Layer-only tests must be this fraction of all but the camera-only ones, which are left to `occlusion`.
   * Smooth scenery through a gap matches both motions most of the time and the layer's alone now and then;
   * paint matches the camera's only by coincidence.
   */
  ownFraction?: number
  /** Paint is closed by this radius, then enclosed holes under `maximumHole` pixels are filled. */
  closing?: number
  maximumHole?: number
  /** A hole stays open when camera-only tests are on average this fraction of its tests. */
  openHole?: number
  /** Cover components under this many pixels are dropped. */
  minimumArea?: number
  /** A pixel is decided after this many tests. */
  minimumTests?: number
  /**
   * Per frame, pixels of drawings in front of the layer. A test skips a pixel covered in either of its
   * frames, where only occlusion could be measured: the first pass has none, a second can pass the silhouettes.
   */
  exclude?: (frame: number) => Uint8Array | undefined
  /**
   * Per frame, pixels nearer planes paint or leave undecided. A test skips a pixel only where they hide it
   * in the first frame or hide where its paint goes in the second. `exclude` also skips a pixel when any
   * plane's destination is covered, right for small drawings, but under trunks covering a third of the
   * frame that discards most of the tests that did see the plane.
   */
  occluders?: (frame: number) => Uint8Array | undefined
  /**
   * Trace each other plane's content at the paint's destination back to where that plane held it in the
   * first frame, which is exact when the other planes move. Off, the check reads the first frame at the
   * destination, the same test when the other planes hold still.
   */
  arrival?: boolean
  /** `exclude` as data: the silhouettes, whose drawings a test skips. */
  drawnBy?: SceneSilhouettes
  /** `occluders` as data: the nearer planes, whose paint and undecided pixels hide this one. */
  occluding?: Pick<RigidLayer, 'atlas' | 'path' | 'cover' | 'decided'>[]
  /**
   * Run the tests on these threads, a range of them each, their counts summed in order. Only with the data
   * forms: `exclude` and `occluders` are functions no thread can be handed.
   */
  pool?: FramePool
  progress?: StageProgress
}

const median = (values: number[]) => [...values].sort((a, b) => a - b)[values.length >> 1] ?? 0

/**
 * Fill the enclosed holes of `mask` under `maximum` pixels whose mean `open` score stays under `openLimit`,
 * then drop components of it under `minimum` pixels.
 */
function tidyCover(mask: Uint8Array, width: number, height: number, maximum: number, open: Float32Array, openLimit: number, minimum: number): Uint8Array {
  const out = mask.slice()
  {
    using source = matFromArray(height, width, CV_8UC1, mask.map(m => m ? 0 : 255)), labels = new Mat(), stats = new Mat(), centroids = new Mat()
    const count = connectedComponentsWithStats(source, labels, stats, centroids, 4), l = labels.data32S, score = new Float32Array(count), s = stats.data32S, columns = stats.cols
    for (let p = 0; p < out.length; p++) score[l[p]] += open[p]
    const fill = new Uint8Array(count)
    for (let label = 1; label < count; label++) {
      const area = s[label * columns + CC_STAT_AREA], left = s[label * columns + CC_STAT_LEFT], top = s[label * columns + CC_STAT_TOP]
      const border = left === 0 || top === 0 || left + s[label * columns + CC_STAT_WIDTH] === width || top + s[label * columns + CC_STAT_HEIGHT] === height
      fill[label] = Number(!border && area < maximum && score[label] / area < openLimit)
    }
    for (let p = 0; p < out.length; p++) if (!out[p] && fill[l[p]]) out[p] = 1
  }
  using solid = matFromArray(height, width, CV_8UC1, out), labels = new Mat(), stats = new Mat(), centroids = new Mat()
  const count = connectedComponentsWithStats(solid, labels, stats, centroids, 8), l = labels.data32S, small = new Uint8Array(count)
  for (let label = 1; label < count; label++) small[label] = Number(stats.data32S[label * stats.cols + CC_STAT_AREA] < minimum)
  for (let p = 0; p < out.length; p++) if (out[p] && small[l[p]]) out[p] = 0
  return out
}

/**
 * Paths of the rigid layers other than the camera: non-camera candidate motions linked into tracks, tracks
 * whose mean motions agree within `merge` pixels joined into one layer (a layer found twice on some pairs
 * splits the greedy linking into several tracks), and a layer kept when measured on `minimumPresence` of
 * the pairs. A pair's step is the median of the layer's candidates there; missing pairs interpolate.
 */
export function rigidPaths(camera: MeasuredCamera, minimumPresence = .5, merge = .5): { path: CameraPath; measured: number; steps: Translation[] }[] {
  const others = camera.motions.map(m => m.slice(1)), pairs = others.length
  const tracks = motionTracks(others).map(track => {
    const present = track.members.filter(m => m !== undefined)
    return { track, dx: present.reduce((s, m) => s + m!.dx, 0) / present.length, dy: present.reduce((s, m) => s + m!.dy, 0) / present.length, support: track.support }
  }).sort((a, b) => b.support - a.support)
  const groups: (typeof tracks)[] = []
  for (const track of tracks) {
    const group = groups.find(g => Math.hypot(g[0].dx - track.dx, g[0].dy - track.dy) <= merge)
    if (group) group.push(track); else groups.push([track])
  }
  return groups.flatMap(group => {
    const measured: (Translation | undefined)[] = []
    for (let pair = 0; pair < pairs; pair++) {
      const found = group.flatMap(({ track }) => track.members[pair] ? [track.members[pair]!] : [])
      measured.push(found.length ? { dx: median(found.map(m => m.dx)), dy: median(found.map(m => m.dy)) } : undefined)
    }
    const present = measured.flatMap((m, i) => m ? [i] : [])
    if (!pairs || present.length < minimumPresence * pairs) return []
    const steps: Translation[] = []
    for (let pair = 0; pair < pairs; pair++) {
      const own = measured[pair]
      if (own) { steps.push(own); continue }
      const before = present.filter(i => i < pair).pop(), after = present.find(i => i > pair)
      const a = measured[before ?? after!]!, b = measured[after ?? before!]!, f = before !== undefined && after !== undefined ? (pair - before) / (after - before) : 0
      steps.push({ dx: a.dx + (b.dx - a.dx) * f, dy: a.dy + (b.dy - a.dy) * f })
    }
    return [{ path: cameraPath(camera.width, camera.height, steps), measured: present.length, steps }]
  })
}

/**
 * Where a rigid layer paints, from frames a baseline apart: a pixel of the layer holds its value in the
 * layer's coordinates, a pixel where the camera's scenery shows through holds it in the camera's. Frames
 * a pair apart cannot tell smooth scenery from paint, as it repeats a few pixels on; each baseline spans
 * one of `displacements` in pixels of relative motion. Pixels neither motion decides are paint only
 * inside enclosed holes that the camera does not explain.
 */
export async function measureRigidCover(source: PixelFrameSource, camera: CameraPath, layer: { path: CameraPath; measured: number },
  options: RigidOptions & { others?: CameraPath[] } = {}): Promise<RigidLayer> {
  return measurePlaneCover(source, layer, [camera, ...(options.others ?? [])], options)
}

/**
 * The same test for any plane against every other one, the camera's included: bit 0 of each test is
 * this plane's motion. Used as is for the camera's own plane when planes lie behind it.
 */
type PlaneCounts = { own: Uint16Array; back: Uint16Array; both: Uint16Array; tested: Uint16Array }

/** A plane's cover tests: every pair of frames a baseline apart (`[first frame, baseline]`), the baselines, and the planes' motions. */
function planeTests(source: PixelFrameSource, path: CameraPath, others: CameraPath[], options: RigidOptions) {
  const displacements = options.displacements ?? [12, 48, 192], strides = options.strides ?? [2, 2, 4], frames = source.count
  // The baselines must separate this plane from the one moving most like it.
  const speed = Math.min(...others.map(other => {
    const relative: number[] = []
    for (let t = 0; t + 1 < frames; t++) {
      const c = other.positions, r = path.positions
      relative.push(Math.hypot(r[t + 1].dx - r[t].dx - (c[t + 1].dx - c[t].dx), r[t + 1].dy - r[t].dy - (c[t + 1].dy - c[t].dy)))
    }
    return median(relative)
  }))
  const baselines = displacements.map(d => Math.max(1, Math.min(Math.floor((frames - 1) / 2), Math.ceil(d / Math.max(speed, 1e-3)))))
  const tests = baselines.flatMap((baseline, k) => {
    const out: [number, number][] = []
    for (let t = 0; t + baseline < frames; t += strides[k] ?? 2) out.push([t, baseline])
    return out
  })
  const planes = [path, ...others]
  const motions = (t: number, u: number) => planes.map(plane => ({ dx: plane.positions[u].dx - plane.positions[t].dx, dy: plane.positions[u].dy - plane.positions[t].dy }))
  return { baselines, tests, planes, motions }
}

/** The cover tests from `range`'s first up to its second, counted per atlas pixel (see `measurePlaneCover`). */
export async function planeCoverCounts(source: PixelFrameSource, path: CameraPath, others: CameraPath[], options: RigidOptions & { noise: number }, range: [number, number]): Promise<PlaneCounts> {
  const atlas = worldAtlas(path), size = atlas.width * atlas.height, { width, height } = source, frameSize = width * height
  const own = new Uint16Array(size), back = new Uint16Array(size), both = new Uint16Array(size), tested = new Uint16Array(size), arrival = options.arrival ?? false
  const { tests, planes, motions } = planeTests(source, path, others, options), all = (1 << planes.length) - 1, noise = options.noise
  const drawn = options.drawnBy, exclude = options.exclude ?? (drawn && ((frame: number) => unpackMask(drawn.frames[frame].packed, frameSize)))
  const nearer = options.occluding as RigidLayer[] | undefined
  const occluders = options.occluders ?? (nearer?.length ? (frame: number) => {
    const union = renderCover(nearer[0], frame, true)
    for (const layer of nearer.slice(1)) { const mask = renderCover(layer, frame, true); for (let p = 0; p < union.length; p++) union[p] |= mask[p] }
    return union
  } : undefined)
  for (let done = range[0]; done < range[1]; done++) {
    await options.progress?.(done, tests.length)
    const [t, baseline] = tests[done], u = t + baseline
    const pair = motions(t, u), { bits, inside } = explainingMotions(await source.frame(t), await source.frame(u), pair, { noise })
    const offset = frameOffset(path, atlas, t), shifts = pair.map(m => [Math.round(m.dx), Math.round(m.dy)]), before = exclude?.(t), after = exclude?.(u)
    const hiddenBefore = occluders?.(t), hiddenAfter = occluders?.(u)
    const covered = (mask: Uint8Array | undefined, x: number, y: number) => !!mask && x >= 0 && y >= 0 && x < width && y < height && mask[y * width + x] === 1
    const [sx, sy] = shifts[0]
    const inFrame = (x: number, y: number) => x >= 0 && y >= 0 && x < width && y < height
    const arrives = (x2: number, y2: number) => {
      if (!inFrame(x2, y2)) return false
      if (!arrival) return !(bits[y2 * width + x2] & ~1)
      for (let k = 1; k < shifts.length; k++) {
        const xk = x2 - shifts[k][0], yk = y2 - shifts[k][1]
        if (!inFrame(xk, yk) || bits[yk * width + xk] & 1 << k) return false
      }
      return true
    }
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const p = y * width + x, b = bits[p], a = (y + offset.y) * atlas.width + x + offset.x
      if (inside[p] !== all) continue
      if (before?.[p] || shifts.some(([dx, dy]) => covered(after, x + dx, y + dy))) continue
      if (hiddenBefore?.[p] || covered(hiddenAfter, x + sx, y + sy)) continue
      if (tested[a] < 65535) tested[a]++
      // Where the layer's paint goes no other plane may explain the frame either: smooth scenery that paint
      // covers by the second frame matches the layer's motion there, yet holds still where it went.
      if (b === 1 && own[a] < 65535 && arrives(x + sx, y + sy)) own[a]++
      else if (b && !(b & 1) && back[a] < 65535) back[a]++
      else if (b & 1 && b & ~1 && both[a] < 65535) both[a]++
    }
  }
  return { own, back, both, tested }
}

export async function measurePlaneCover(source: PixelFrameSource, layer: { path: CameraPath; measured: number }, others: CameraPath[], options: RigidOptions = {}): Promise<RigidLayer> {
  const { path } = layer, atlas = worldAtlas(path), size = atlas.width * atlas.height, closing = options.closing ?? 2, frames = source.count
  const { baselines, tests, motions } = planeTests(source, path, others, options)
  // Scenery that changes slowly would pass for noise across a baseline; neighboring frames measure it.
  const samples: number[] = []
  for (let k = 0; k < 5 && frames > 1; k++) {
    const t = Math.min(frames - 2, Math.floor((k + .5) * (frames - 1) / 5))
    samples.push(explainingMotions(await source.frame(t), await source.frame(t + 1), motions(t, t + 1)).noise)
  }
  const noise = samples.filter(Number.isFinite).sort((a, b) => a - b)[samples.length >> 1]
  const { pool, progress, exclude, occluders, ...rest } = options
  const counts = pool && !exclude && !occluders
    ? await (async () => {
      const parts = await pool.map<PlaneCounts>('planeCounts', shareDeep({ path, others, options: { ...rest, noise } }), splitRange(0, tests.length, pool.size * 3))
      const sum = parts[0]
      for (const part of parts.slice(1)) for (const key of ['own', 'back', 'both', 'tested'] as const) {
        const into = sum[key], from = part[key]
        for (let a = 0; a < into.length; a++) into[a] = Math.min(65535, into[a] + from[a])
      }
      return sum
    })()
    : await planeCoverCounts(source, path, others, { ...options, noise }, [0, tests.length])
  const { own, back, both, tested } = counts
  // Only this layer's motion explaining a pixel is paint. Another plane's alone is weaker evidence against:
  // a drawing held in front of the layer, or a nearer plane, shows it too, so paint tolerates `occlusion`
  // times as much.
  const occlusion = options.occlusion ?? 3, minimum = options.minimumOwn ?? 3, fraction = options.ownFraction ?? .3
  const paint = new Uint8Array(size)
  for (let a = 0; a < size; a++) paint[a] = own[a] >= minimum && own[a] * occlusion >= back[a] && own[a] >= fraction * (tested[a] - back[a]) ? 255 : 0
  // Flat paint repeats in both coordinates and decides nothing; small gaps inside paint are paint.
  using painted = matFromArray(atlas.height, atlas.width, CV_8UC1, paint), closed = new Mat()
  using kernel = getStructuringElement(MORPH_ELLIPSE, { width: 2 * closing + 1, height: 2 * closing + 1 })
  morphologyEx(painted, closed, MORPH_CLOSE, kernel)
  // A hole is flat paint unless the camera alone explains it most of the time: scenery seen through a gap.
  // Filling leans generous, as `refineRigidCover` later drops what the camera plate explains.
  const open = new Float32Array(size)
  for (let a = 0; a < size; a++) open[a] = tested[a] ? back[a] / tested[a] : 0
  const cover = tidyCover(closed.data.map(v => Number(v !== 0)), atlas.width, atlas.height, options.maximumHole ?? 6000, open, options.openHole ?? .3, options.minimumArea ?? 256)
  const decided = new Uint8Array(size), minimumTests = options.minimumTests ?? 3
  for (let a = 0; a < size; a++) decided[a] = Number(tested[a] >= minimumTests || cover[a] === 1)
  return { path, atlas, measured: layer.measured, depth: pathSpeed(path), baselines, own, back, both, tested, cover, decided }
}

/** Median step length of a path in pixels per frame. */
export function pathSpeed(path: CameraPath): number {
  const { positions } = path, steps: number[] = []
  for (let t = 0; t + 1 < positions.length; t++) steps.push(Math.hypot(positions[t + 1].dx - positions[t].dx, positions[t + 1].dy - positions[t].dy))
  return median(steps)
}

/** A plane to measure: a found rigid path, or the camera's own plane and the backdrop once planes lie behind it. */
export type PlaneEntry = { path: CameraPath; measured: number; camera?: true; backdrop?: true }

/**
 * The scene's planes back to front. In a pan, scenery moves the way the camera's own plane does and the
 * farther the slower, so a plane is behind the camera's when it is slower and its median step points the
 * same way. With none behind, the found planes are all in front, faster nearer, and the camera's plane is
 * the plate as before. Otherwise the camera's own plane joins between them and the farthest plane becomes
 * the backdrop. Speed is only a parallax prior: a plane moving on its own, or scenery sliding behind a
 * still foreground, gets the wrong depth.
 */
export function orderPlanes(camera: CameraPath, found: { path: CameraPath; measured: number }[]): PlaneEntry[] {
  const heading = (path: CameraPath) => {
    const { positions } = path, dx: number[] = [], dy: number[] = []
    for (let t = 0; t + 1 < positions.length; t++) { dx.push(positions[t + 1].dx - positions[t].dx); dy.push(positions[t + 1].dy - positions[t].dy) }
    return [median(dx), median(dy)]
  }
  const speed = pathSpeed(camera), [cx, cy] = heading(camera)
  const planes = found.map(entry => ({ entry: { path: entry.path, measured: entry.measured } as PlaneEntry, speed: pathSpeed(entry.path), heading: heading(entry.path) }))
  const behind = planes.filter(p => p.speed < speed && p.heading[0] * cx + p.heading[1] * cy > 0).sort((a, b) => a.speed - b.speed)
  const front = planes.filter(p => !behind.includes(p)).sort((a, b) => a.speed - b.speed)
  if (!behind.length) return front.map(p => p.entry)
  const own: PlaneEntry = { path: { width: camera.width, height: camera.height, positions: camera.positions }, measured: camera.positions.length - 1, camera: true }
  return [{ ...behind[0].entry, backdrop: true }, ...behind.slice(1).map(p => p.entry), own, ...front.map(p => p.entry)]
}

/**
 * In a follow shot the camera tracks the characters and the whole background painting slides with one
 * plane (street-busy: sky, mountains and forest together at 11.5 px per frame behind still characters), so
 * outside the drawings the camera's coordinates hold no still plate. Over frames `gap` apart, every
 * `stride` frames, each plane is scored on the pixels at least `away` from its cover (and undecided pixels)
 * and outside the drawings in both frames: a pixel its step explains better than the camera's by `margin` codes of luma,
 * each measured from its median change over the pair (the shot's lighting), is a win, the other way round
 * a loss, a tie neither. The plane winning at least `fraction` of the decided pixels, the most of any, and
 * at least `support` of all it scored (`won`), becomes the backdrop: first in the list, cover and decided all ones, so the
 * camera plate is empty and the drawings carve against it at any depth. Planes already behind the
 * camera's leave the list as it is.
 */
export async function promoteBackdrop(source: PixelFrameSource, camera: CameraPath, layers: RigidLayer[], drawn: (frame: number) => Uint8Array | undefined,
  options: { gap?: number; stride?: number; fraction?: number; support?: number; margin?: number; step?: number; away?: number } = {}): Promise<{ layers: RigidLayer[]; share: number[]; won: number[] }> {
  if (!layers.length || layers.some(layer => layer.camera || layer.backdrop)) return { layers, share: [], won: [] }
  const gap = options.gap ?? 10, stride = options.stride ?? 5, fraction = options.fraction ?? 2 / 3, margin = options.margin ?? 1, step = options.step ?? 2, away = options.away ?? 8
  const support = options.support ?? .2, { width, height } = source, wins = layers.map(() => 0), losses = layers.map(() => 0), scored = layers.map(() => 0)
  const sample = (luma: Float32Array, x: number, y: number) => {
    const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0, p = y0 * width + x0
    return (luma[p] * (1 - fx) + luma[p + 1] * fx) * (1 - fy) + (luma[p + width] * (1 - fx) + luma[p + width + 1] * fx) * fy
  }
  const shift = (path: CameraPath, t: number, u: number) => [path.positions[u].dx - path.positions[t].dx, path.positions[u].dy - path.positions[t].dy]
  for (let t = 0; t + gap < source.count; t += stride) {
    const u = t + gap, a = pixelLuma(await source.frame(t)), b = pixelLuma(await source.frame(u)), before = drawn(t), after = drawn(u), [cx, cy] = shift(camera, t, u)
    for (const [k, layer] of layers.entries()) {
      // Paint the cover missed lies beside it and favors the plane, whatever the scenery does: score only
      // pixels `away` from the cover.
      using covered = matFromArray(height, width, CV_8UC1, renderCover(layer, t, true)), grown = new Mat(), kernel = getStructuringElement(MORPH_RECT, { width: 2 * away + 1, height: 2 * away + 1 })
      dilate(covered, grown, kernel)
      const cover = grown.data, [px, py] = shift(layer.path, t, u), owns: number[] = [], stills: number[] = []
      for (let y = 2; y < height - 2; y += step) for (let x = 2; x < width - 2; x += step) {
        const p = y * width + x
        if (cover[p] || before?.[p]) continue
        const qx = x + px, qy = y + py, rx = x + cx, ry = y + cy
        if (qx < 1 || qy < 1 || qx >= width - 2 || qy >= height - 2 || rx < 1 || ry < 1 || rx >= width - 2 || ry >= height - 2) continue
        if (after?.[Math.round(qy) * width + Math.round(qx)] || after?.[Math.round(ry) * width + Math.round(rx)]) continue
        owns.push(sample(b, qx, qy) - a[p]); stills.push(sample(b, rx, ry) - a[p])
      }
      // The shot's lighting moves every difference alike (street-busy's sky darkens through the shot), so each
      // hypothesis is measured from its own median change.
      const ownShift = median(owns), stillShift = median(stills)
      scored[k] += owns.length
      for (let i = 0; i < owns.length; i++) {
        const own = Math.abs(owns[i] - ownShift), still = Math.abs(stills[i] - stillShift)
        if (own + margin < still) wins[k]++
        else if (still + margin < own) losses[k]++
      }
    }
  }
  // A ratio over a handful of decided pixels says nothing: street-busy's painting wins most of what it
  // scores, while a still sky ties nearly everywhere and leaves only the paint the cover missed to decide.
  const share = layers.map((_, k) => wins[k] + losses[k] ? wins[k] / (wins[k] + losses[k]) : 0), won = layers.map((_, k) => scored[k] ? wins[k] / scored[k] : 0)
  const best = share.indexOf(Math.max(...share))
  if (share[best] < fraction || won[best] < support) return { layers, share, won }
  const all = new Uint8Array(layers[best].cover.length).fill(1)
  return { layers: [{ ...layers[best], cover: all, decided: all.slice(), backdrop: true }, ...layers.filter((_, k) => k !== best)], share, won }
}

/**
 * Covers for planes in back-to-front order, measured front to back: each plane is tested against every
 * other one, and only where the planes already measured in front of it leave it visible. The backdrop is
 * never measured, and one already built is reused, as is every other plane's order. With a camera entry
 * the other planes follow their paint to where it arrives; without one this is `measureRigidCover` for
 * each plane.
 */
export async function measureScenePlanes(source: PixelFrameSource, camera: CameraPath, planes: (PlaneEntry | RigidLayer)[], options: RigidOptions = {}): Promise<RigidLayer[]> {
  const hasCamera = planes.some(plane => plane.camera), out: RigidLayer[] = new Array(planes.length)
  for (let k = planes.length - 1; k >= 0; k--) {
    const plane = planes[k]
    if (plane.backdrop) {
      if ('cover' in plane) { out[k] = plane; continue }
      const atlas = worldAtlas(plane.path), size = atlas.width * atlas.height, none = new Uint16Array(size), all = new Uint8Array(size).fill(1)
      out[k] = { path: plane.path, atlas, measured: plane.measured, depth: pathSpeed(plane.path), backdrop: true, baselines: [], own: none, back: none, both: none, tested: none, cover: all, decided: all }
      continue
    }
    const nearer = out.slice(k + 1).map(({ atlas, path, cover, decided }) => ({ atlas, path, cover, decided }))
    const others = [...(hasCamera ? [] : [camera]), ...planes.filter((_, j) => j !== k).map(other => other.path)]
    const measured = await measurePlaneCover(source, plane, others, { ...options, arrival: options.arrival ?? hasCamera, ...(nearer.length ? { occluding: nearer } : {}) })
    out[k] = plane.camera ? { ...measured, camera: true } : measured
  }
  return out
}

/**
 * Per frame, what hides plane `index` of a back-to-front list: `exclude` (drawings in front), and every
 * nearer plane's cover and undecided pixels grown by `rim` pixels, where that plane's antialiased edge
 * mixes into what is behind it. `exclude` itself when no plane is nearer.
 */
export function hiddenBy(layers: RigidLayer[], index: number, exclude?: (frame: number) => Uint8Array | undefined, rim = 1): ((frame: number) => Uint8Array | undefined) | undefined {
  const nearer = layers.slice(index + 1), { width, height } = layers[index]?.path ?? { width: 0, height: 0 }
  if (!nearer.length) return exclude
  return frame => {
    const hidden = new Uint8Array(width * height)
    for (const layer of nearer) { const mask = renderCover(layer, frame, true); for (let p = 0; p < hidden.length; p++) hidden[p] |= mask[p] }
    using mask = matFromArray(height, width, CV_8UC1, hidden), grown = new Mat(), kernel = getStructuringElement(MORPH_RECT, { width: 2 * rim + 1, height: 2 * rim + 1 })
    dilate(mask, grown, kernel)
    const out = grown.data.slice(), base = exclude?.(frame)
    if (base) for (let p = 0; p < out.length; p++) out[p] |= base[p] ? 1 : 0
    return out
  }
}

/**
 * Drop cover what lies behind the layer explains: the camera's plate, or `behind` for a plane with planes
 * behind it. A narrow gap of smooth scenery between two pieces of paint holds still in the layer's
 * coordinates while paint crosses its scenery, so motion alone calls it paint, but its pixels show what is
 * behind at their own positions, where paint only matches it by coincidence. A cover pixel is dropped when
 * at least `minimumAgree` frames, and `fraction` of the frames where what is behind is known, match it
 * within `tolerance` codes. `exclude` keeps drawings and nearer planes in front out of the count.
 */
export async function refineRigidCover(source: PixelFrameSource, camera: CameraPath, plate: LayerPlate, layer: RigidLayer,
  options: { tolerance?: number; fraction?: number; minimumAgree?: number; exclude?: (frame: number) => Uint8Array | undefined; behind?: Behind; progress?: StageProgress } = {}): Promise<RigidLayer & { dropped: number }> {
  const tolerance = options.tolerance ?? 6, fraction = options.fraction ?? .5, minimumAgree = options.minimumAgree ?? 3
  const { atlas, path, cover } = layer, { width, height } = source, agree = new Uint16Array(cover.length), known = new Uint16Array(cover.length)
  for (let frame = 0; frame < source.count; frame++) {
    await options.progress?.(frame, source.count)
    const rendered = options.behind ? options.behind(frame) : renderPlate(plate, camera, frame), pixels = (await source.frame(frame)).data, offset = frameOffset(path, atlas, frame), skip = options.exclude?.(frame)
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const p = y * width + x, a = (y + offset.y) * atlas.width + x + offset.x, q = p * 3
      if (!cover[a] || !rendered.known[p] || skip?.[p]) continue
      known[a]++
      const d = Math.max(Math.abs(pixels[q] - rendered.data[q]), Math.abs(pixels[q + 1] - rendered.data[q + 1]), Math.abs(pixels[q + 2] - rendered.data[q + 2]))
      if (d <= tolerance) agree[a]++
    }
  }
  const refined = cover.slice()
  let dropped = 0
  for (let a = 0; a < refined.length; a++) if (refined[a] && agree[a] >= minimumAgree && agree[a] >= fraction * known[a]) { refined[a] = 0; dropped++ }
  return { ...layer, cover: refined, dropped }
}

/** Where plane `index` of a back-to-front list shows on one frame: its cover, outside every nearer plane's cover and undecided pixels. */
export function planeShown(layers: RigidLayer[], index: number, frame: number): Uint8Array {
  const shown = renderCover(layers[index], frame)
  for (const layer of layers.slice(index + 1)) { const nearer = renderCover(layer, frame, true); for (let p = 0; p < shown.length; p++) if (nearer[p]) shown[p] = 0 }
  return shown
}

/**
 * Add cover where the layer's content holds still in its own coordinates and what lies behind does not
 * explain it: the inside of a smooth trunk wider than the tests' shifts matches every motion, so no test
 * calls it paint, and it touches the frame's edges, so no hole filling reaches it. Every atlas pixel gets
 * a candidate color, the trimmed mean of the frames where nothing in front hides it (`exclude`); a pixel
 * outside the cover is claimed when at least `minimumFrames` frames saw it, `fraction` of them match the
 * candidate within `tolerance` codes, and what lies behind (the camera plate, or `behind`) misses them by
 * `margin` codes more on average, and it connects to the cover through other claimed pixels.
 */
export async function claimRigidCover(source: PixelFrameSource, camera: CameraPath, plate: LayerPlate, layer: RigidLayer,
  options: { tolerance?: number; fraction?: number; margin?: number; minimumFrames?: number; exclude?: (frame: number) => Uint8Array | undefined; behind?: Behind; progress?: StageProgress } = {}): Promise<RigidLayer & { claimed: number }> {
  const tolerance = options.tolerance ?? 6, fraction = options.fraction ?? .7, margin = options.margin ?? 6, minimumFrames = options.minimumFrames ?? 6
  const { atlas, path, cover } = layer, { width, height } = source, size = cover.length, all = new Uint8Array(size).fill(1)
  const candidate = await buildRigidPlate(source, { ...layer, cover: all }, options.exclude)
  const probe: RigidLayer = { ...layer, cover: all, decided: all, plate: candidate, matte: undefined }
  const seen = new Uint16Array(size), agree = new Uint16Array(size), own = new Float32Array(size), missed = new Float32Array(size)
  for (let frame = 0; frame < source.count; frame++) {
    await options.progress?.(frame, source.count)
    const behind = options.behind ? options.behind(frame) : renderPlate(plate, camera, frame), mine = renderPlane(probe, frame)
    const pixels = (await source.frame(frame)).data, offset = frameOffset(path, atlas, frame), skip = options.exclude?.(frame)
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const p = y * width + x, a = (y + offset.y) * atlas.width + x + offset.x, q = p * 3
      if (cover[a] || skip?.[p] || mine.unknown[p] || !behind.known[p]) continue
      let e = 0, b = 0
      for (let c = 0; c < 3; c++) { e = Math.max(e, Math.abs(pixels[q + c] - mine.rgba[p * 4 + c])); b = Math.max(b, Math.abs(pixels[q + c] - behind.data[q + c])) }
      seen[a]++; own[a] += e; missed[a] += b
      if (e <= tolerance) agree[a]++
    }
  }
  // Smooth paint is bounded by paint the tests found: a claim grows from the cover, so a candidate alone in
  // a gap, where what lies behind happens to be poorly known, stays out.
  const eligible = new Uint8Array(size), claimed = cover.slice(), decided = layer.decided.slice(), queue = new Int32Array(size)
  for (let a = 0; a < size; a++) eligible[a] = Number(!cover[a] && seen[a] >= minimumFrames && agree[a] >= fraction * seen[a] && missed[a] >= own[a] + margin * seen[a])
  let head = 0, tail = 0
  const reach = (a: number) => { if (eligible[a]) { eligible[a] = 0; claimed[a] = 1; decided[a] = 1; queue[tail++] = a } }
  for (let a = 0; a < size; a++) if (cover[a]) queue[tail++] = a
  while (head < tail) {
    const a = queue[head++], x = a % atlas.width
    if (x > 0) reach(a - 1)
    if (x < atlas.width - 1) reach(a + 1)
    if (a >= atlas.width) reach(a - atlas.width)
    if (a + atlas.width < size) reach(a + atlas.width)
  }
  let count = 0
  for (let a = 0; a < size; a++) count += claimed[a] - cover[a]
  return { ...layer, cover: claimed, decided, claimed: count }
}

/** The layer's cover on one frame's pixel grid, at the frame's integer placement; `undecided` also marks pixels nobody decided. */
export function renderCover(layer: RigidLayer, frame: number, undecided = false): Uint8Array {
  const { path, atlas, cover, decided } = layer, { width, height } = path, offset = frameOffset(path, atlas, frame), out = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const a = (y + offset.y) * atlas.width + x + offset.x
    out[y * width + x] = cover[a] || (undecided && !decided[a]) ? 1 : 0
  }
  return out
}

/**
 * Frames with the planes in front peeled off. Where the nearer planes' known premultiplied color C and
 * alpha A cover a pixel only partly, as on a defocused rim, what shows behind them is (frame - C) / (1 - A),
 * so a plate built from these frames takes those pixels too instead of blends. Pixels they cover by more
 * than `most`, or where one of them is unknown, join `exclude` in the returned mask. Nearer planes need
 * their plates, and their mattes for the rims.
 */
export function peelNearer(source: PixelFrameSource, nearer: RigidLayer[], exclude?: (frame: number) => Uint8Array | undefined, most = .9): { source: PixelFrameSource; exclude: (frame: number) => Uint8Array } {
  const size = source.width * source.height
  let last: { frame: number; data: Float32Array; mask: Uint8Array } | undefined
  const peel = async (frame: number) => {
    if (last?.frame === frame) return last
    const pixels = (await source.frame(frame)).data, color = new Float32Array(size * 3), alpha = new Float32Array(size), mask = new Uint8Array(size), extra = exclude?.(frame)
    for (const layer of nearer) {
      const { rgba, unknown } = renderPlane(layer, frame)
      for (let p = 0; p < size; p++) {
        if (unknown[p]) { mask[p] = 1; continue }
        const a = Math.min(1, Math.max(0, rgba[p * 4 + 3]))
        if (a < 1e-3) continue
        for (let c = 0; c < 3; c++) color[p * 3 + c] = rgba[p * 4 + c] + (1 - a) * color[p * 3 + c]
        alpha[p] = a + (1 - a) * alpha[p]
      }
    }
    const data = new Float32Array(size * 3)
    for (let p = 0; p < size; p++) {
      if (alpha[p] > most || extra?.[p]) mask[p] = 1
      for (let c = 0; c < 3; c++) data[p * 3 + c] = mask[p] ? pixels[p * 3 + c] : (pixels[p * 3 + c] - color[p * 3 + c]) / (1 - alpha[p])
    }
    last = { frame, data, mask }
    return last
  }
  return {
    source: { ...source, frame: async frame => ({ width: source.width, height: source.height, data: (await peel(frame)).data }) },
    exclude: frame => last?.frame === frame ? last.mask : new Uint8Array(size).fill(1),
  }
}

/**
 * What hides plane `index` of a back-to-front list, as data a worker can rebuild it from: the drawings
 * (`silhouettes`) and the nearer planes' covers, as `hiddenBy` makes them. Only each plane's placement and
 * cover are read, so `planeHiding` keeps those alone.
 */
export type PlaneHiding = { layers: Pick<RigidLayer, 'atlas' | 'path' | 'cover' | 'decided'>[]; index: number; silhouettes?: SceneSilhouettes }

export function planeHiding(layers: RigidLayer[], index: number, silhouettes?: SceneSilhouettes): PlaneHiding {
  return { layers: layers.map(({ atlas, path, cover, decided }) => ({ atlas, path, cover, decided })), index, ...(silhouettes ? { silhouettes } : {}) }
}

/** The mask `hiddenBy` gives for a `PlaneHiding`. */
export function hiding(description: PlaneHiding): ((frame: number) => Uint8Array | undefined) | undefined {
  const { silhouettes } = description, size = silhouettes ? silhouettes.width * silhouettes.height : 0
  return hiddenBy(description.layers as RigidLayer[], description.index, silhouettes && (frame => unpackMask(silhouettes.frames[frame].packed, size)))
}

/** What a plane's plate samples: frames under its cover, outside `hidden`, their lighting taken out by `unlit` when given. */
export type RigidPlateSampling = { layer: Pick<RigidLayer, 'atlas' | 'path' | 'cover' | 'decided'>; margin: number; hidden?: PlaneHiding; unlit?: PlateDrift }

function rigidSampler(source: PixelFrameSource, sampling: RigidPlateSampling, exclude?: (frame: number) => Uint8Array | undefined) {
  const extra = sampling.hidden ? hiding(sampling.hidden) : exclude, layer = sampling.layer as RigidLayer
  const outside = (frame: number) => {
    const covered = renderCover(layer, frame), more = extra?.(frame), mask = new Uint8Array(covered.length)
    for (let p = 0; p < mask.length; p++) mask[p] = Number(!covered[p] || !!more?.[p])
    return mask
  }
  const frame = async (t: number) => {
    const pixels = await source.frame(t)
    if (!sampling.unlit) return pixels
    const data = pixels.data.slice()
    addDrift(data, pixels.width, pixels.height, sampling.unlit, t)
    return { ...pixels, data }
  }
  return { layer, outside, frame }
}

/** One sampling pass of a plane's plate over the frames from `range`'s first up to its second; with `reference`, only samples near it. */
export async function rigidPlateSamples(source: PixelFrameSource, sampling: RigidPlateSampling, range: [number, number], reference?: PlateReference,
  exclude?: (frame: number) => Uint8Array | undefined): Promise<PlateStatistics> {
  const { layer, outside, frame } = rigidSampler(source, sampling, exclude), statistics = plateStatistics(layer.atlas)
  for (let t = range[0]; t < range[1]; t++) addPlateSamples(statistics, layer.path, t, await frame(t), outside(t), sampling.margin, reference)
  return statistics
}

/** Every sample's luma of a plane's plate over the frames of `range`, for `medianReference` (see `mergeLumaSamples`). */
export async function rigidLumaSamples(source: PixelFrameSource, sampling: RigidPlateSampling, range: [number, number], exclude?: (frame: number) => Uint8Array | undefined): Promise<PlateLumaSamples> {
  const { layer, outside, frame } = rigidSampler(source, sampling, exclude), samples = plateLumaSamples(layer.atlas, range[1] - range[0])
  for (let t = range[0]; t < range[1]; t++) addLumaSamples(samples, layer.path, t, await frame(t), outside(t), sampling.margin)
  return samples
}

/** A plane plate's drift grids over the frames of `range`, measured away from its rim (the lighting is never taken out here). */
export async function rigidPlateDrift(source: PixelFrameSource, sampling: RigidPlateSampling, plate: LayerPlate, cell: number, range: [number, number],
  exclude?: (frame: number) => Uint8Array | undefined): Promise<{ columns: number; rows: number; frames: Float32Array[] }> {
  const { layer, outside } = rigidSampler(source, { ...sampling, unlit: undefined }, exclude), frames: Float32Array[] = []
  let columns = 0, rows = 0
  for (let t = range[0]; t < range[1]; t++) {
    // A rim mixes what lies behind into the frame, so the drift is measured away from it.
    using mask = matFromArray(source.height, source.width, CV_8UC1, outside(t)), away = new Mat(), kernel = getStructuringElement(MORPH_RECT, { width: 7, height: 7 })
    dilate(mask, away, kernel)
    const measured = measureDrift(renderPlate(plate, layer.path, t), await source.frame(t), away.data, cell)
    columns = measured.columns; rows = measured.rows; frames.push(measured.grid)
  }
  return { columns, rows, frames }
}

/**
 * The layer's paint: a trimmed mean in its own coordinates of every frame pixel under its cover, outside
 * `exclude`. With `drift`, each frame also gets the drift the camera plate carries, on cells of that many
 * frame pixels, measured on the paint's interior: the shot's lighting changes while the paint holds still.
 * With `median`, the trim is around each pixel's median luma (`medianReference`) rather than its mean, so
 * paint a missed drawing covers in under half the frames stays out. `exclude` may be a `PlaneHiding`, and
 * then with `pool` every pass runs over ranges of frames on its threads, merged in order (the plate
 * matches to float rounding).
 */
export async function buildRigidPlate(source: PixelFrameSource, layer: RigidLayer, exclude?: ((frame: number) => Uint8Array | undefined) | PlaneHiding,
  options: { margin?: number; floor?: number; drift?: number; median?: boolean; progress?: StageProgress; pool?: FramePool } = {}): Promise<LayerPlate> {
  const margin = options.margin ?? 1, floor = options.floor ?? 4, count = source.count, cell = options.drift ?? 0, median = !!options.median
  const hidden = exclude && typeof exclude === 'object' ? exclude : undefined, closure = typeof exclude === 'function' ? exclude : undefined
  const sampling: RigidPlateSampling = { layer: { atlas: layer.atlas, path: layer.path, cover: layer.cover, decided: layer.decided }, margin, ...(hidden ? { hidden } : {}) }
  const pool = closure ? undefined : options.pool, all: [number, number] = [0, count], ranges = pool && splitRange(0, count, pool.size)
  const shared = pool && shareDeep(sampling)
  const steps = median && cell ? 6 : cell ? 3 : 2
  let step = 0
  const tick = () => options.progress?.(step++, steps)
  const samplesPass = async (reference?: PlateReference, unlit?: PlateDrift) => {
    await tick()
    if (!pool) return rigidPlateSamples(source, { ...sampling, ...(unlit ? { unlit } : {}) }, all, reference, closure)
    const parts = await pool.map<PlateStatistics>('rigidPlateSamples', { sampling: { ...shared!, ...(unlit ? { unlit: shareDeep(unlit) } : {}) }, ...(reference ? { reference: shareDeep(reference) } : {}) }, ranges!)
    for (const part of parts.slice(1)) mergePlateStatistics(parts[0], part)
    return parts[0]
  }
  const lumaPass = async (unlit?: PlateDrift) => {
    await tick()
    if (!pool) return rigidLumaSamples(source, { ...sampling, ...(unlit ? { unlit } : {}) }, all, closure)
    return mergeLumaSamples(await pool.map<PlateLumaSamples>('rigidLumaSamples', { sampling: { ...shared!, ...(unlit ? { unlit: shareDeep(unlit) } : {}) } }, ranges!))
  }
  const driftPass = async (plate: LayerPlate): Promise<PlateDrift> => {
    await tick()
    const parts = pool ? await pool.map<{ columns: number; rows: number; frames: Float32Array[] }>('rigidPlateDrift', { sampling: shared, plate: shareDeep(plate), cell }, ranges!)
      : [await rigidPlateDrift(source, sampling, plate, cell, all, closure)]
    return { cell, columns: parts[0].columns, rows: parts[0].rows, frames: parts.flatMap(p => p.frames) }
  }
  if (!median || !cell) {
    const reference = median ? medianReference(await lumaPass(), floor) : plateReference(await samplesPass(), floor)
    const plate = finishPlate(await samplesPass(reference))
    return cell ? { ...plate, drift: await driftPass(plate) } : plate
  }
  // The shot's lighting spreads each pixel's samples over the frames that saw it, and a pixel a drawing hid in
  // the middle of the shot keeps an early and a late group, of which a median picks one, differently from its
  // neighbor. So the lighting of a plate trimmed around the mean comes out of every frame first.
  const rough = finishPlate(await samplesPass(plateReference(await samplesPass(), floor))), lighting = await driftPass(rough)
  const unlit: PlateDrift = { ...lighting, frames: lighting.frames.map(grid => grid.map(v => -v)) }
  const plate = finishPlate(await samplesPass(medianReference(await lumaPass(unlit), floor), unlit))
  return { ...plate, drift: await driftPass(plate) }
}

/**
 * A rigid layer's edge: `slot` maps atlas pixels within the rim band to entries of `alpha` and of
 * `color` (premultiplied, three per entry); -1 elsewhere. `identified` entries (`solved` of them) had
 * alpha measured from the scenery behind them changing; the others borrow it, so only their composite is
 * exact. Alpha NaN: too few frames.
 */
export type RigidMatte = { slot: Int32Array; alpha: Float32Array; color: Float32Array; identified: Uint8Array; solved: number }

/**
 * Unmix the rim of a rigid layer from what shows behind it. A layer pixel slides over changing scenery,
 * so its observations follow `frame = G + (1 - alpha) * behind` with one premultiplied color G and one
 * alpha for every frame: least squares over the frames gives alpha = 1 - cov(frame, behind) / var(behind)
 * summed over channels. Frames are resampled onto the layer's atlas grid, and the camera plate with them,
 * so every observation of an atlas pixel is the same point of the layer. Pixels within `band` of the
 * cover's edge are solved where the scenery behind them varied by at least `minimumSpread` codes; frames
 * where `exclude` (drawings or nearer planes in front) or an unknown plate touches the pixel are skipped.
 * What is behind is the camera plate unless `behind` renders the farther planes instead.
 */
export async function matteRigidLayer(source: PixelFrameSource, camera: CameraPath, plate: LayerPlate, layer: RigidLayer,
  options: { band?: number; minimumSpread?: number; minimumFrames?: number; exclude?: (frame: number) => Uint8Array | undefined; behind?: Behind; progress?: StageProgress } = {}): Promise<RigidMatte> {
  const band = options.band ?? 2, minimumSpread = options.minimumSpread ?? 6, minimumFrames = options.minimumFrames ?? 4
  const { atlas, path, cover } = layer, { width, height } = source, size = atlas.width * atlas.height
  const edge = new Uint8Array(size)
  for (let y = 1; y < atlas.height - 1; y++) for (let x = 1; x < atlas.width - 1; x++) {
    const a = y * atlas.width + x
    if (cover[a] !== cover[a - 1] || cover[a] !== cover[a + 1] || cover[a] !== cover[a - atlas.width] || cover[a] !== cover[a + atlas.width]) edge[a] = 255
  }
  using edges = matFromArray(atlas.height, atlas.width, CV_8UC1, edge), grown = new Mat(), kernel = getStructuringElement(MORPH_RECT, { width: 2 * band - 1, height: 2 * band - 1 })
  dilate(edges, grown, kernel)
  const slot = new Int32Array(size).fill(-1), rim = grown.data
  let slots = 0
  for (let a = 0; a < size; a++) if (rim[a]) slot[a] = slots++
  // Per slot: frames, and sums of behind, behind squared (over channels), frame minus behind, and their product.
  const n = new Uint16Array(slots), sb = new Float32Array(slots * 3), sbb = new Float32Array(slots), sy = new Float32Array(slots * 3), syb = new Float32Array(slots)
  for (let frame = 0; frame < source.count; frame++) {
    await options.progress?.(frame, source.count)
    const position = path.positions[frame], offset = frameOffset(path, atlas, frame)
    const behind = options.behind ? options.behind(frame) : renderPlate(plate, camera, frame), skip = options.exclude?.(frame)
    using transform = matFromArray(2, 3, CV_64FC1, [1, 0, position.dx - Math.round(position.dx), 0, 1, position.dy - Math.round(position.dy)])
    using frameMat = matFromArray(height, width, CV_32FC3, (await source.frame(frame)).data), behindMat = matFromArray(height, width, CV_32FC3, behind.data)
    using warpedFrame = new Mat(), warpedBehind = new Mat()
    warpAffine(frameMat, warpedFrame, transform, { width, height }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
    warpAffine(behindMat, warpedBehind, transform, { width, height }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
    const o = warpedFrame.data32F, b = warpedBehind.data32F
    for (let y = 3; y < height - 3; y++) for (let x = 3; x < width - 3; x++) {
      const p = y * width + x, k = slot[(y + offset.y) * atlas.width + x + offset.x]
      if (k < 0 || skip?.[p] || !behind.known[p] || !behind.known[p - 1] || !behind.known[p + 1] || !behind.known[p - width] || !behind.known[p + width]) continue
      n[k]++
      for (let c = 0; c < 3; c++) {
        const bc = b[p * 3 + c], yc = o[p * 3 + c] - bc
        sb[k * 3 + c] += bc; sy[k * 3 + c] += yc; sbb[k] += bc * bc; syb[k] += yc * bc
      }
    }
  }
  const alpha = new Float32Array(slots).fill(NaN), color = new Float32Array(slots * 3), identified = new Uint8Array(slots)
  let solved = 0
  for (let k = 0; k < slots; k++) {
    if (n[k] < minimumFrames) continue
    let variance = sbb[k], covariance = syb[k]
    for (let c = 0; c < 3; c++) { variance -= sb[k * 3 + c] ** 2 / n[k]; covariance -= sb[k * 3 + c] * sy[k * 3 + c] / n[k] }
    // Spread of the scenery behind, per channel and frame; below it alpha is not identifiable.
    if (variance / (3 * n[k]) < minimumSpread ** 2) continue
    alpha[k] = Math.min(1, Math.max(0, -covariance / variance)); identified[k] = 1; solved++
  }
  // Over scenery that barely changes any alpha recomposes the same frames once its color is solved against
  // the mean behind, so it borrows the mean of identified alphas within two pixels, or the cover's.
  for (let a = 0; a < size; a++) {
    const k = slot[a]
    if (k < 0 || n[k] < minimumFrames || identified[k]) continue
    const x = a % atlas.width, y = (a - x) / atlas.width
    let sum = 0, count = 0
    for (let yy = Math.max(0, y - 2); yy <= Math.min(atlas.height - 1, y + 2); yy++) for (let xx = Math.max(0, x - 2); xx <= Math.min(atlas.width - 1, x + 2); xx++) {
      const j = slot[yy * atlas.width + xx]
      if (j >= 0 && identified[j]) { sum += alpha[j]; count++ }
    }
    alpha[k] = count ? sum / count : cover[a]
  }
  for (let k = 0; k < slots; k++) if (alpha[k] >= 0) for (let c = 0; c < 3; c++) color[k * 3 + c] = (sy[k * 3 + c] + alpha[k] * sb[k * 3 + c]) / n[k]
  return { slot, alpha, color, identified, solved }
}

/** Premultiplied RGBA of a layer on its atlas, and 255 where what it contributes is unknown; rebuilt when its plate or matte is replaced. */
const layerImages = new WeakMap<Uint8Array, { plate?: LayerPlate; matte?: RigidMatte; rgba: Float32Array; unknown: Uint8Array }>()
function layerImage(layer: RigidLayer): { rgba: Float32Array; unknown: Uint8Array } {
  const cached = layerImages.get(layer.cover)
  if (cached && cached.plate === layer.plate && cached.matte === layer.matte) return cached
  const { cover, decided, matte, plate } = layer, size = cover.length, rgba = new Float32Array(size * 4), unknown = new Uint8Array(size)
  for (let a = 0; a < size; a++) {
    const k = matte ? matte.slot[a] : -1
    if (k >= 0 && matte!.alpha[k] >= 0) {
      for (let c = 0; c < 3; c++) rgba[a * 4 + c] = matte!.color[k * 3 + c]
      rgba[a * 4 + 3] = matte!.alpha[k]
    } else if (cover[a]) {
      if (!plate?.count[a]) { unknown[a] = 255; continue }
      for (let c = 0; c < 3; c++) rgba[a * 4 + c] = plate.data[a * 3 + c]
      rgba[a * 4 + 3] = 1
    } else if (!decided[a]) unknown[a] = 255
  }
  const image = { plate, matte, rgba, unknown }
  layerImages.set(cover, image)
  return image
}

/**
 * One plane alone on a frame's pixel grid, as `renderScene` places it: premultiplied color and alpha
 * (four per pixel), resampled at its sub-pixel position, and 255 in `unknown` where what it contributes is
 * not known (paint never observed, or a pixel nobody decided). Needs the plane's plate.
 */
export function renderPlane(layer: RigidLayer, frame: number): { rgba: Float32Array; unknown: Uint8Array } {
  const { rgba, unknown } = layerImage(layer), { atlas } = layer, { width, height } = layer.path, position = layer.path.positions[frame]
  using transform = matFromArray(2, 3, CV_64FC1, [1, 0, -(position.dx + atlas.x), 0, 1, -(position.dy + atlas.y)])
  using image = matFromArray(atlas.height, atlas.width, CV_32FC4, rgba), warped = new Mat()
  warpAffine(image, warped, transform, { width, height }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_CONSTANT, [0, 0, 0, 0])
  // Cubic taps reach two atlas pixels, as in `renderPlate`.
  using holes = matFromArray(atlas.height, atlas.width, CV_8UC1, unknown), grown = new Mat(), sampled = new Mat()
  using kernel = getStructuringElement(MORPH_ELLIPSE, { width: 5, height: 5 })
  dilate(holes, grown, kernel)
  warpAffine(grown, sampled, transform, { width, height }, INTER_NEAREST | WARP_INVERSE_MAP, BORDER_CONSTANT, [255, 255, 255, 255])
  const out = warped.data32F.slice(), drift = layer.plate?.drift
  // The frame's lighting on the paint, in proportion to how much of the pixel the plane covers.
  if (drift?.frames[frame]) {
    const field = new Float32Array(width * height * 3)
    addDrift(field, width, height, drift, frame)
    for (let p = 0; p < width * height; p++) { const a = out[p * 4 + 3]; if (a > 0) for (let c = 0; c < 3; c++) out[p * 4 + c] += a * field[p * 3 + c] }
  }
  return { rgba: out, unknown: sampled.data.slice() }
}

/**
 * The scene without its drawings: the camera plate with the rigid layers composited over it in order,
 * back to front, each resampled at its sub-pixel position as premultiplied color and alpha: its plate
 * where it covers, and its matte, when solved, on its rim. A pixel is unknown where a layer's contribution
 * is (paint never observed, or a pixel nobody decided), or where it is not opaque and what is behind is.
 */
export function renderScene(plate: LayerPlate, camera: CameraPath, layers: RigidLayer[], frame: number): { data: Float32Array; known: Uint8Array } {
  const out = renderPlate(plate, camera, frame), { width, height } = camera
  for (const layer of layers) {
    if (!layer.plate) continue
    const { rgba: w, unknown: gap } = renderPlane(layer, frame)
    for (let p = 0; p < width * height; p++) {
      const a = Math.min(1, Math.max(0, w[p * 4 + 3]))
      if (gap[p]) { out.known[p] = 0; continue }
      if (a < 1e-3) continue
      for (let c = 0; c < 3; c++) out.data[p * 3 + c] = w[p * 4 + c] + (1 - a) * out.data[p * 3 + c]
      if (a > .999) out.known[p] = 1
    }
  }
  return out
}
