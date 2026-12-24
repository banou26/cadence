/** The reference's files under $CADENCE_GOLDEN, which the dev server hands on (vite.config.ts). The newest KEEP bytes stay
 * in memory: both graphics cards go through the same shots at once, with the checks of one shot after each other. The
 * largest shot takes 4.4 GB. Nobody writes into what they are given. */

const KEEP = 5 * 2 ** 30
const kept = new Map<string, { bytes: Promise<ArrayBuffer>, size: number }>()
let held = 0

const load = async (path: string, start?: number, length?: number) => {
  const r = await fetch(`/golden/${path}`, start === undefined ? {} : { headers: { Range: `bytes=${start}-${start + length! - 1}` } })
  if (!r.ok) throw new Error(`${path}: ${r.status} ${await r.text()}`)
  const bytes = await r.arrayBuffer()
  if (length !== undefined && bytes.byteLength !== length) throw new Error(`${path}: ${bytes.byteLength} bytes for ${length}`)
  return bytes
}

/** A file, or `length` bytes of it from `start`. */
export const golden = (path: string, start?: number, length?: number) => {
  const key = [path, start, length].join()
  let one = kept.get(key)
  // the newest last
  if (one) kept.delete(key)
  else {
    const made = one = { bytes: load(path, start, length), size: 0 }
    made.bytes.then(({ byteLength }) => {
      if (kept.get(key) !== made) return
      held += made.size = byteLength
      for (const [k, old] of kept) {
        if (held <= KEEP) break
        kept.delete(k)
        held -= old.size
      }
    }, () => { kept.delete(key) })
  }
  kept.set(key, one)
  return one.bytes
}
export const goldenText = async (path: string) => new TextDecoder().decode(await golden(path))
export const goldenJson = async <T>(path: string) => JSON.parse(await goldenText(path)) as T
/** A file that is stored compressed. */
export const goldenGz = async (path: string) =>
  new Response(new Blob([await golden(path)]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
