/** The reference's files under $CADENCE_GOLDEN, which the dev server hands on (vite.config.ts), read in blocks and one
 * block ahead: a request for each picture took twice as long. The newest KEEP bytes stay in memory, since both graphics
 * cards go through the same shots at once, with the checks of one shot after each other. The largest shot takes 4.4 GB. */

const BLOCK = 2 ** 26, KEEP = 5 * 2 ** 30
const kept = new Map<string, { block: Promise<ArrayBuffer>, size: number }>()
let held = 0

const load = async (path: string, k: number) => {
  const r = await fetch(`/golden/${path}`, { headers: { Range: `bytes=${k * BLOCK}-${(k + 1) * BLOCK - 1}` } })
  if (r.status === 416) return new ArrayBuffer(0) // the file ends where this block begins
  if (!r.ok) throw new Error(`${path}: ${r.status} ${await r.text()}`)
  return r.arrayBuffer()
}
const blockOf = (path: string, k: number) => {
  const key = `${k} ${path}`
  let one = kept.get(key)
  // the newest last
  if (one) kept.delete(key)
  else {
    const made = one = { block: load(path, k), size: 0 }
    made.block.then(({ byteLength }) => {
      if (kept.get(key) !== made) return
      held += made.size = byteLength
      for (const [old, { size }] of kept) {
        if (held <= KEEP) break
        kept.delete(old)
        held -= size
      }
    }, () => { kept.delete(key) })
  }
  kept.set(key, one)
  return one.block
}

/** `length` bytes of a file from `start`, or the whole file. */
export const golden = async (path: string, start = 0, length = Infinity) => {
  const parts: Uint8Array[] = []
  let size = 0
  for (let k = Math.floor(start / BLOCK); size < length; k++) {
    const block = await blockOf(path, k), from = Math.max(0, start - k * BLOCK)
    if (block.byteLength === BLOCK) void blockOf(path, k + 1).catch(() => undefined)
    const part = new Uint8Array(block, from, Math.min(block.byteLength - from, length - size))
    parts.push(part)
    size += part.length
    if (block.byteLength < BLOCK) break
  }
  if (length !== Infinity && size !== length) throw new Error(`${path}: ${size} bytes for ${length}`)
  const bytes = new Uint8Array(size)
  let at = 0
  for (const part of parts) {
    bytes.set(part, at)
    at += part.length
  }
  return bytes.buffer
}
export const goldenText = async (path: string) => new TextDecoder().decode(await golden(path))
export const goldenJson = async <T>(path: string) => JSON.parse(await goldenText(path)) as T
/** A picture's R G B with room for a fourth value, as the renderer's store takes it. */
export const rgba16 = (rgb: Uint16Array) => {
  const out = new Uint16Array(rgb.length / 3 * 4)
  for (let i = 0, j = 0; i < out.length; i += 4, j += 3) {
    out[i] = rgb[j]!
    out[i + 1] = rgb[j + 1]!
    out[i + 2] = rgb[j + 2]!
  }
  return out
}
/** A file that is stored compressed. */
export const goldenGz = async (path: string) =>
  new Response(new Blob([await golden(path)]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
