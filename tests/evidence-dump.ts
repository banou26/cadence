import { mkdir, readFile, writeFile } from 'node:fs/promises'
import type { CameraPath } from '../src/pixel-drawings.ts'
import type { MeasuredEvidence, SceneSilhouettes } from '../src/pixel-layers.ts'
import type { RigidLayer } from '../src/pixel-rigid.ts'

/**
 * An annotated evidence on disk, for runs that reuse it instead of measuring it again (REUSE_EVIDENCE):
 * - evidence.bin, per pair: u32 atlas indices, then flags, luma before and luma after, one byte each;
 * - others.bin and others-backward.bin: each pair's packed mask of the pixels only another rigid motion
 *   explains, back to back, which keep other layers' pixels out of silhouettes and plates;
 * - scene.json: the atlas, the frame size, the pair counts and the packed mask size, plus `extra`.
 * Without the others masks a reuse run silhouettes and plates what a full run cleared.
 */
export async function dumpEvidence(dir: string, evidence: MeasuredEvidence, extra: Record<string, unknown> = {}): Promise<void> {
  await mkdir(dir, { recursive: true })
  const packed = evidence.others[0]?.length ?? 0
  await writeFile(`${dir}/scene.json`, JSON.stringify({ ...extra, atlas: evidence.atlas, width: evidence.camera.width, height: evidence.camera.height, counts: evidence.pairs.map(p => p.indices.length), packed }))
  await writeFile(`${dir}/evidence.bin`, Buffer.concat(evidence.pairs.flatMap(p => [Buffer.from(p.indices.buffer, p.indices.byteOffset, p.indices.byteLength), Buffer.from(p.flags), Buffer.from(p.before ?? new Uint8Array(p.flags.length)), Buffer.from(p.after ?? new Uint8Array(p.flags.length))])))
  await writeFile(`${dir}/others.bin`, Buffer.concat(evidence.others.map(m => Buffer.from(m))))
  await writeFile(`${dir}/others-backward.bin`, Buffer.concat(evidence.othersBackward.map(m => Buffer.from(m))))
}

/** The evidence `dumpEvidence` wrote, on `camera`. Summaries and change options are not kept. */
export async function loadEvidence(dir: string, camera: CameraPath): Promise<MeasuredEvidence> {
  const scene = JSON.parse(await readFile(`${dir}/scene.json`, 'utf8')), bytes = await readFile(`${dir}/evidence.bin`), pairs: MeasuredEvidence['pairs'] = []
  let at = 0
  for (const n of scene.counts as number[]) {
    const indices = new Uint32Array(bytes.buffer.slice(bytes.byteOffset + at, bytes.byteOffset + at + n * 4)); at += n * 4
    const flags = new Uint8Array(bytes.subarray(at, at + n)); at += n
    const before = new Uint8Array(bytes.subarray(at, at + n)); at += n
    const after = new Uint8Array(bytes.subarray(at, at + n)); at += n
    pairs.push({ indices, flags, before, after })
  }
  // Dumps written before the masks were kept have none: such a run clears less than the full run did.
  const masks = async (file: string) => {
    const packed = scene.packed as number | undefined
    if (!packed) return []
    const all = await readFile(`${dir}/${file}`)
    return pairs.map((_, k) => new Uint8Array(all.subarray(k * packed, (k + 1) * packed)))
  }
  return { camera, atlas: scene.atlas, dilation: 1, inkDilation: 0, pairs, summaries: [], options: {} as MeasuredEvidence['options'], others: await masks('others.bin'), othersBackward: await masks('others-backward.bin') }
}

/**
 * A scene stage's state for the probes (`tests/pixel-backdrop-view.ts` and the others): the evidence as
 * `dumpEvidence` writes it, silhouettes.bin (one packed mask per frame, back to back) and the planes back to
 * front, each one's atlas, path and flags in rigid.json and its cover then decided bytes in rigid-<k>.bin.
 */
export async function dumpScene(dir: string, evidence: MeasuredEvidence, silhouettes: SceneSilhouettes, rigid: RigidLayer[], extra: Record<string, unknown> = {}): Promise<void> {
  await dumpEvidence(dir, evidence, extra)
  await writeFile(`${dir}/silhouettes.bin`, Buffer.concat(silhouettes.frames.map(f => Buffer.from(f.packed))))
  await writeFile(`${dir}/rigid.json`, JSON.stringify(rigid.map(layer => ({ atlas: layer.atlas, path: layer.path, baselines: layer.baselines, depth: layer.depth, camera: !!layer.camera, backdrop: !!layer.backdrop }))))
  for (const [k, layer] of rigid.entries()) await writeFile(`${dir}/rigid-${k}.bin`, Buffer.concat([Buffer.from(layer.cover), Buffer.from(layer.decided)]))
}
