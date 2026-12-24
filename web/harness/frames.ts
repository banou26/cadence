// Which picture a frame that WebCodecs handed over shows (decode1, part 1).
// The ground truth is the reference's decode itself: every frame of the clip decoded in software by ffmpeg, its Y plane
// at every 4th row and column (tools/clip.py thumbs). A frame read here (VideoFrame.copyTo as RGBA, the luma row of the
// matrix it was converted with at the same points) is compared, by the mean absolute difference in 8 bit codes, with
// the reference's frames n - 8 .. n + 8; the reference's frames are compared with frame n the same way, so that a held
// drawing (two source frames the same picture) can be told from a wrong frame afterwards.

type Unit = { offset: number, size: number, key: boolean, n: number }
type Index = { codec: string, stream: Record<string, string | number>, bytes: number, units: Unit[] }

const REACH = 8
const W = 1920, H = 1080

const ranged = async (url: string, start: number, size: number) => {
  const response = await fetch(url, { headers: { Range: `bytes=${start}-${start + size - 1}` } })
  if (response.status !== 206) throw new Error(`${url} ${start}+${size}: ${response.status}`)
  const bytes = new Uint8Array(await response.arrayBuffer())
  if (bytes.length !== size) throw new Error(`${url} ${start}+${size}: ${bytes.length} bytes`)
  return bytes
}

/** A clip's units by index, read from the stream in blocks of at least 8 MB by ranges, so a decode in order makes a few
 * hundred requests and a seek one. */
export const clipOf = async (name: string) => {
  const index = await (await fetch(`/golden/clips/${name}.json`)).json() as Index
  const url = `/golden/clips/${name}.es`
  let block = { start: 0, bytes: new Uint8Array(0) }
  const data = async (i: number) => {
    const u = index.units[i]!
    if (u.offset < block.start || u.offset + u.size > block.start + block.bytes.length) {
      const size = Math.min(index.bytes - u.offset, Math.max(u.size, 8 << 20))
      block = { start: u.offset, bytes: await ranged(url, u.offset, size) }
    }
    return block.bytes.subarray(u.offset - block.start, u.offset - block.start + u.size)
  }
  return { index, data }
}

type Thumbs = { frames: number, bits: number, step: number, at: number, width: number, height: number }

/** The reference's thumbs, in blocks of 32 frames kept in a small cache, as values in 8 bit codes of luma. */
export const truthOf = async (name: string) => {
  const meta = await (await fetch(`/golden/clips/${name}-thumbs.json`)).json() as Thumbs
  const size = meta.width * meta.height
  const value = Float32Array.from({ length: 1 << meta.bits }, (_, y) => (meta.bits === 10 ? 255 * (y - 64) / 876 : 255 * (y - 16) / 219))
  const blocks = new Map<number, Promise<Float32Array[]>>()
  const BLOCK = 32
  const block = (b: number) => {
    if (!blocks.has(b)) {
      const first = b * BLOCK, count = Math.min(BLOCK, meta.frames - first)
      blocks.set(b, ranged(`/golden/clips/${name}.thumbs`, first * size * 2, count * size * 2).then((bytes) => {
        const codes = new Uint16Array(bytes.buffer, bytes.byteOffset, count * size)
        return Array.from({ length: count }, (_, k) => {
          const out = new Float32Array(size)
          for (let i = 0, o = k * size; i < size; i++) out[i] = value[codes[o + i]!]!
          return out
        })
      }))
      if (blocks.size > 12) blocks.delete(blocks.keys().next().value!)
    }
    return blocks.get(b)!
  }
  const frame = async (n: number) => (n < 0 || n >= meta.frames ? undefined : (await block(Math.floor(n / BLOCK)))[n % BLOCK])
  return { meta, size, frame }
}
type Truth = Awaited<ReturnType<typeof truthOf>>

/** A frame's luma at the thumbs' points, in 8 bit codes, from its RGBA. */
export const thumbOf = (rgba: Uint8Array, row: [number, number, number], t: Thumbs, width = W) => {
  const out = new Float32Array(t.width * t.height)
  let k = 0
  for (let y = t.at; y < H; y += t.step) {
    for (let x = t.at; x < width; x += t.step) {
      const i = 4 * (y * width + x)
      out[k++] = row[0] * rgba[i]! + row[1] * rgba[i + 1]! + row[2] * rgba[i + 2]!
    }
  }
  return out
}

const distance = (a: Float32Array, b: Float32Array) => {
  let s = 0
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i]! - b[i]!)
  return s / a.length
}

const round3 = (x: number) => Math.round(x * 1000) / 1000

/** Against the ground truth: the distance of the frame read to the reference's frames n - REACH .. n + REACH (d), and of
 * the reference's frame n to the same (D); null past the clip's ends. */
export const judge = async (truth: Truth, n: number, thumb: Float32Array) => {
  const own = await truth.frame(n)
  const d: (number | null)[] = [], D: (number | null)[] = []
  const frames: (Float32Array | undefined)[] = []
  for (let j = -REACH; j <= REACH; j++) {
    const r = await truth.frame(n + j)
    frames.push(r)
    d.push(r ? round3(distance(thumb, r)) : null)
  }
  // the reference's frames against its frame n, needed only when the read is not nearest its own (a right read's D is
  // left null)
  const nearest = d.every((v, k) => k === REACH || v === null || d[REACH]! < v)
  for (const r of frames) D.push(r && own && !nearest ? round3(distance(own, r)) : null)
  return { d, D }
}

/** A right read lies within this many codes of its own picture at the mean (measured: right reads of the HEVC episode
 * 0.24 at the median, 2.4 at most; of the H.264 one in hardware 4.2 at most, on a flash), garbage 50 to 120. */
const ABS = 8
const UNDECIDED = 0.05

/** What a read is, from its distances: right (within ABS of its own picture and nearer it than any frame within REACH
 * that is another picture), `held` (right, and nearer still to a neighbour that is the same picture in the reference: D
 * under `same`), else wrong, `by` frames off (the nearest other picture). A read far from every frame (garbage) is wrong
 * even where it lies nearest its own frame. */
export const verdictOf = (d: (number | null)[], D: (number | null)[], same: number) => {
  const own = d[REACH]!
  let by = 0, best = Infinity, near = 0, nearest = Infinity
  d.forEach((v, k) => {
    if (k === REACH || v === null) return
    if (v < nearest) { nearest = v; near = k - REACH }
    const twin = D[k] !== null && D[k]! <= same
    if (!twin && v < best) { best = v; by = k - REACH }
  })
  const margin = best / Math.max(own, 1e-6)
  if (own <= ABS && own < best) return nearest < own ? { kind: 'held' as const, by: near, margin } : { kind: 'right' as const, by: 0, margin }
  // nearer another picture by under 5% of its own distance: the truth cannot tell (a still credit under grain, every
  // frame 0.2 to 0.4 codes from the next, the read 1.0 from all), counted apart
  if (own <= ABS && own - best < UNDECIDED * own) return { kind: 'undecided' as const, by, margin }
  return { kind: 'wrong' as const, by, margin }
}

/** Where a wrong read's picture comes from, looking back past REACH: the nearest of the reference's frames n - 48 ..
 * n - REACH - 1, and its distance. */
export const lookBack = async (truth: Truth, n: number, thumb: Float32Array) => {
  let by = 0, best = Infinity
  for (let j = -48; j < -REACH; j++) {
    const r = await truth.frame(n + j)
    if (!r) continue
    const v = distance(thumb, r)
    if (v < best) { best = v; by = j }
  }
  return { by, d: round3(best) }
}

/** A seeded generator, so a run repeated reads the same frames. */
export const lcg = (seed: number) => {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 2 ** 32
  }
}
