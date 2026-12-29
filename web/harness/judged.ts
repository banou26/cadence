import type { Power } from '../src/device.ts'
import type { Matrix } from '../src/seeds/host.ts'

import { bind, open, pipeline, read, storage } from '../src/device.ts'
import { f16bits, f32 } from '../src/host.ts'
import { cardOn, matrixWords } from '../src/link/card.ts'
import { finer, motionOf } from '../src/link/chains.ts'
import { alignmentTimes } from '../src/link/measure.ts'
import { tracksOn } from '../src/link/tracks.ts'
import { IDENTITY_MATRIX, shift } from '../src/seeds/host.ts'
import judgedWgsl from '../src/wgsl/judged.wgsl?raw'

const CELLS = 32400

/** Numbers from 0 to 1 that are the same in every run. */
const drawn = (seed: number) => () => {
  seed = (seed + 0x6D2B79F5) | 0
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32
}

/** The shader's sums of doubles against the host's, and their two float32: any two numbers up to 70 binary places apart,
 * equal ones of both signs, zeros, and what lies on or just beside half of the last digit. */
export const judgedSums = async (power: Power, count = 1 << 16) => {
  const g = await open(power), { device } = g
  const added = await pipeline(device, 'added', judgedWgsl + `
    @group(0) @binding(1) var<storage, read_write> pairs: array<vec4u>;
    @group(0) @binding(2) var<storage, read_write> sums: array<vec4u>;
    @compute @workgroup_size(64)
    fn added(@builtin(global_invocation_id) id: vec3u) {
      let s = plus(pairs[id.x].xy, pairs[id.x].zw);
      sums[id.x] = vec4u(s, bitcast<vec2u>(words(s)));
    }`, {}, 'added')
  const random = drawn(11), sign = () => random() < 0.5 ? -1 : 1, zero = () => random() < 0.5 ? -0 : 0
  const pairs = new Float64Array(2 * count)
  for (let i = 0; i < count; i++) {
    const e = Math.floor(60 * random()) - 30, a = sign() * (1 + random()) * 2 ** e, half = 2 ** (e - 53)
    const b = [
      () => sign() * (1 + random()) * 2 ** (e - Math.floor(70 * random())),
      () => sign() * half * (1 + sign() * 2 ** -Math.floor(1 + 52 * random())),
      () => sign() * half,
      () => random() < 0.5 ? -a : zero(),
    ][i % 4]!()
    pairs.set(random() < 0.5 ? [a, b] : [b, i % 64 === 3 ? zero() : a], 2 * i)
  }
  const P = storage(device, pairs), S = storage(device, 16 * count)
  const e = device.createCommandEncoder(), pass = e.beginComputePass()
  pass.setPipeline(added)
  pass.setBindGroup(0, bind(device, added, [undefined, P, S]))
  pass.dispatchWorkgroups(count / 64)
  pass.end()
  device.queue.submit([e.finish()])
  const got = await read(device, S), sums = new Float64Array(got), words = new Float32Array(got)
  const wrong = { sum: 0, words: 0 }
  for (let i = 0; i < count; i++) {
    const sum = pairs[2 * i]! + pairs[2 * i + 1]!, high = f32(sum)
    if (!Object.is(sums[2 * i], sum)) wrong.sum++
    if (!Object.is(words[4 * i + 2], high) || !Object.is(words[4 * i + 3], f32(sum - high))) wrong.words++
  }
  device.destroy()
  return { count, wrong, uncaptured: [...g.uncaptured] }
}

/** The words the card makes between the measurements of a step (src/wgsl/judged.wgsl), against the host's own doubles:
 * translations and similarities as the alignments leave them, starts with the last digits a solved motion can have, and
 * zeros of both signs. A third of the refined motions lie too far from the expected place. */
export const judgedWords = async (power: Power, count = 2048) => {
  const g = await open(power), { device } = g
  const enlarge = await pipeline(device, 'enlarge', judgedWgsl, {}, 'enlarge'), found = await pipeline(device, 'found', judgedWgsl, {}, 'found')
  const random = drawn(7)
  const about = (size: number) => (2 * random() - 1) * size
  // a state's two float32 as a step pass can leave them: the low one anywhere below the high one's last digit
  const parts = (x: number) => { const hi = f32(x); return [hi, f32((random() - 0.5) * 2 ** (Math.floor(Math.log2(Math.abs(hi) || 2 ** -40)) - 24 - Math.floor(9 * random())))] as const }
  const cases = Array.from({ length: count }, (_, i) => {
    const nil = i & 1 ? 0 : -0, turned = i % 4 > 1
    const scale = 1 + about(0.02), turn = turned ? about(0.02) : nil
    const tiny = i % 8 === 7 ? about(1e-19) : nil
    const m = [turned ? scale : 1, turned ? -turn : nil, about(10 ** (Math.floor(8 * random()) - 5)), turn, turned ? scale : 1, about(10 ** (Math.floor(8 * random()) - 5)), tiny, nil, 1]
    const state = new Float32Array(18)
    m.forEach((x, k) => { const [hi, lo] = x === 0 || x === 1 ? [x, i % 16 > 7 ? nil : 0] : parts(x); state[k] = hi; state[9 + k] = lo })
    const host = Array.from({ length: 9 }, (_, k) => state[k]! + state[9 + k]!)
    const large = finer(host, 2), far = i % 3 === 0 ? 3 : 1
    const expected = shift(large).map((x) => f32(x + about(1) * far + (far > 1 ? 2 * Math.sign(about(1)) : 0)))
    const init = motionOf(expected)
    const near = Math.max(...shift(large).map((x, k) => Math.abs(x - expected[k]!)))
    return { state, host, expected, init, near, start: matrixWords(near <= 2 ? large : init), words: matrixWords(host) }
  })
  // each case its own 2,304 bytes of states and jobs, 256 of the question and 72 words of matrices
  const states = new Float32Array(count * 576), jobs = new Float32Array(count * 576), asks = new Uint32Array(count * 64)
  cases.forEach((c, i) => {
    states.set(c.state, 576 * i)
    states.set(matrixWords(c.init), 576 * i + 256)
    jobs.set(c.init.map(f32), 576 * i + 256)
    asks.set(new Uint32Array(Float32Array.from(c.expected).buffer), 64 * i)
  })
  const run = async (entry: 'enlarge' | 'found') => {
    const S = storage(device, states), J = storage(device, jobs), M = storage(device, count * 512)
    const A = device.createBuffer({ size: asks.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    device.queue.writeBuffer(A, 0, asks)
    const e = device.createCommandEncoder(), pass = e.beginComputePass(), p = entry === 'enlarge' ? enlarge : found
    pass.setPipeline(p)
    for (let i = 0; i < count; i++) {
      const at = { buffer: S, offset: 2304 * i, size: 2304 }, inputs: (GPUBindingResource | undefined)[] = [{ buffer: A, offset: 256 * i, size: 48 }]
      if (entry === 'enlarge') inputs[10] = { buffer: J, offset: 2304 * i, size: 2304 }
      else inputs[3] = { buffer: M, offset: 512 * i, size: 512 }
      inputs[11] = at
      pass.setBindGroup(0, bind(device, p, inputs))
      pass.dispatchWorkgroups(1)
    }
    pass.end()
    device.queue.submit([e.finish()])
    const out = { states: new Float32Array(await read(device, S)), jobs: new Float32Array(await read(device, J)), mats: new Float32Array(await read(device, M)) }
    for (const b of [S, J, M, A]) b.destroy()
    return out
  }
  const off = (got: Float32Array, at: number, want: ArrayLike<number>) => Array.from(want).some((x, k) => !Object.is(x, got[at + k]))
  const big = await run('enlarge')
  // the final state of the full size lies in the second place
  cases.forEach((c, i) => states.set(c.state, 576 * i + 256))
  const last = await run('found')
  const wrong = { start: 0, state: 0, job: 0, base: 0, motion: 0 }
  cases.forEach((c, i) => {
    if (off(big.states, 576 * i + 512, c.start)) wrong.start++
    if (off(big.states, 576 * i + 256, c.start)) wrong.state++
    if (off(big.jobs, 576 * i + 256, c.start.subarray(0, 9))) wrong.job++
    // the first and the third matrix are the votes' bases
    if (off(last.mats, 128 * i, new Float32Array(18)) || off(last.mats, 128 * i + 36, new Float32Array(18))) wrong.base++
    if (off(last.mats, 128 * i + 18, c.words) || off(last.mats, 128 * i + 54, c.words)) wrong.motion++
  })
  device.destroy()
  return { count, near: cases.filter((c) => c.near <= 2).length, wrong, uncaptured: [...g.uncaptured] }
}

/** Whole judged steps on made-up pictures: each answer of the one read against the same question asked alone, and the
 * submissions the answers took. */
export const judgedStep = async (power: Power, full: boolean) => {
  const g = await open(power), W = 1920, H = 1080
  const tex = (x: number, y: number) => 0.5 + 0.2 * Math.sin(x * 0.021 + y * 0.007) + 0.15 * Math.sin(x * 0.011 - y * 0.027) + 0.1 * Math.cos(x * 0.053 + y * 0.029)
  // each picture the one before panned, and from the third on also enlarged
  const steps: Matrix[] = [[1, 0, 5.3, 0, 1, -2.2, 0, 0, 1], [1, 0, 5.1, 0, 1, -2.4, 0, 0, 1], [1.004, -0.001, 2.5, 0.001, 1.004, 1.5, 0, 0, 1]]
  const picture = (k: number) => {
    const out = new Float32Array(W * H)
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      let u = x, v = y
      for (const m of steps.slice(0, k).reverse()) {
        const d = m[0]! * m[4]! - m[1]! * m[3]!, a = u - m[2]!, b = v - m[5]!
        ;[u, v] = [(m[4]! * a - m[1]! * b) / d, (m[0]! * b - m[3]! * a) / d]
      }
      out[y * W + x] = f32(tex(u, v))
    }
    return out
  }
  const pictures = [0, 1, 2, 3].map(picture)
  const f32s = pictures.map((p) => storage(g.device, p))
  const frames = full ? f32s : pictures.map((p) => storage(g.device, Uint16Array.from(p, f16bits)))
  const card = await cardOn(g, frames, 0.02, () => new Float32Array(CELLS), undefined, undefined, full)
  // the integrated GPU would not group a step
  card.votesPerSubmit = () => 2
  const times = alignmentTimes()
  times.packer.packs = () => true
  times.flight.fits = () => true
  const tr = await tracksOn(g, card, frames, (q) => f32s[q]!, 0.02, undefined, times)
  const cells = Float32Array.from({ length: CELLS }, (_, i) => i % 240 > 40 && i % 240 < 200 && i > 240 * 20 && i < 240 * 110 ? 1 - (i % 5) / 8 : 0)
  const region = card.put(cells), wide = card.put(cells.map((x) => x ? 1 : 0.25))
  const still = Array.from({ length: 4 }, () => IDENTITY_MATRIX)
  const text = (x: unknown) => JSON.stringify(x, (_, v) => Object.is(v, -0) ? '-0' : v)
  // Compare both reductions, including empty workgroups following a dense vote.
  // The motion here is already known so the two dispatches can read it independently.
  const votes = []
  for (const area of [wide, region]) {
    for (const [q, base] of steps.entries()) {
      const motion = steps[(q + 1) % steps.length]!
      const asks = [null, base].map((m) => ({ q, region: area, asks: [{ seen: area, base: m, ms: [motion] }] }))
      const both = card.queue(asks, false)
      both.answers(await card.flush(both.reads))
      const paired = card.last.groups
      await card.askMany(asks)
      const alone = card.last.groups
      votes.push({ equal: text(paired) === text(alone), different: text(alone[0]) !== text(alone[1]) })
    }
  }
  const out = []
  for (const { q, by, refine, model, others } of [
    { q: 0, by: 0.6, refine: true, model: 'translation', others: [] },
    { q: 1, by: 0.9, refine: false, model: 'translation', others: [still] },
    // too far for the refined motion to be believed
    { q: 1, by: 4, refine: true, model: 'translation', others: [] },
    { q: 2, by: 0.7, refine: true, model: 'similarity', others: [still] },
  ]) {
    const expected = shift(steps[q]!).map((x, i) => x + by * (i % 2 ? 1 : -1)), init = motionOf(expected)
    const ask = async () => {
      const before = card.stats.submits + tr.align.stats.submits
      const near = refine ? (await tr.ops.refined([{ q, region, m: init }], model))[0]! : init
      const believed = Math.max(...shift(near).map((x, i) => Math.abs(x - expected[i]!))) <= 2
      const [m] = await tr.ops.measure([{ q, span: 1, init: believed ? near : init, region }], model)
      const votes = await tr.ops.votes!([{ q, region, m: m!, base: null }, { q, region, m: m!, base: motionOf(expected) }], 2)
      const vote = await tr.ops.vote(q, region, m!, null)
      const submits = card.stats.submits + tr.align.stats.submits - before
      const search = await tr.ops.search(q, init, wide, others, model)
      return { near, believed, m, votes, vote, submits, search: search && { ...search, cells: Array.from(await card.region(search.cells)) } }
    }
    const alone = await ask()
    const before = card.stats.submits
    await tr.ops.judge!({ q, region, init, expected, refine, model, wide, others })
    const reads = card.stats.submits - before
    const told = await ask()
    out.push({
      believed: alone.believed, reads, submits: [alone.submits, told.submits], searched: !!alone.search,
      same: text({ ...alone, submits: 0 }) === text({ ...told, submits: 0 }),
      moved: Math.max(...shift(alone.m!).map((x, i) => Math.abs(x - shift(steps[q]!)[i]!))),
    })
  }
  tr.destroy()
  card.destroy()
  g.device.destroy()
  return { steps: out, votes, uncaptured: [...g.uncaptured] }
}
