import { mapAsync, onSubmittedWorkDone } from '@banou/ponyfill/webgpu'
import { median } from './host.ts'

/** How long a submit may take, in ms. An integrated GPU's kernel resets its ring on a long one (a 4 s submit did here,
 * 2026-11-24), and the same GPU often draws the screen; 25 ms is a quarter of the 100 ms the engine allows itself. */
export const TARGET = 25

/** The step of the GPU's clock as Chrome gives it without --enable-webgpu-developer-features, in ms: every timestamp a
 * multiple of 0.065536 ms on both adapters here (2026-11-26). A reading is a time within one step, so a submit that
 * reads 0 took under one step, never nothing. */
export const STEP = 0.066

/** Cuts a run of passes into submits that each take about `target` ms on the device the engine was given, by what its
 * own submits measured there. Nothing in adapter.info decides it: a viewer's Chrome gives `type` only with
 * --enable-webgpu-developer-features. A kind of pass not yet measured goes out one at a time, each submit awaited; once
 * measured, a run of it goes out whole while the measure says it fits, so a fast device is never cut. */
export type Pace = {
  /** How many of the `left` passes of kind `name` the next submit holds: one while the kind is unmeasured. */
  size: (name: string, left: number) => number
  /** A submit of `count` passes of kind `name` took `ms`, from an idle queue (`clean`) or behind other submits; `gpu`:
   * on the GPU's own clock. */
  took: (name: string, count: number, ms: number, clean: boolean, gpu?: boolean) => void
  /** Kind `name` is measured afresh: its work is sent another way from now on. */
  forget: (name: string) => void
}

// A kind's cost is a time a pass measured, latency included, so never under what a pass takes. A submit of at least as
// many passes as the one the cost came from replaces it (a device that slowed shows there); a smaller one may only
// lower it, since its wait weighs more on each pass (on a fast card a group of 3 would cut the next group of 359). A
// time read behind other submits can read short, down to nothing (the one before it resolved late, or both resolved
// in one turn of the page): it only raises a cost and never founds one, so a kind stays one pass a submit until a
// submit from an idle queue has measured it. A time on the GPU's clock holds no wait: there a cost rises to the dearest a
// unit has been, and normally only a group eight times larger lowers it. The same kind costs up to several times more on
// other data (a refinement's jobs over scattered reads; a piece too small to fill the GPU), and a cost lowered by the
// cheapest sent groups of 181 ms on the AMD part.
/** Allow each named pass to retry larger groups after sustained cheap readings on the GPU's own clock. */
export const pacer = (target = TARGET, ...recover: string[]): Pace => {
  const cost = new Map<string, { per: number, count: number, fast?: number }>()
  return {
    size: (name, left) => {
      const known = cost.get(name)
      return known ? Math.min(left, Math.max(1, Math.floor(target / known.per))) : 1
    },
    took: (name, count, ms, clean, gpu = false) => {
      const per = ms / count
      const known = cost.get(name)
      if (gpu) {
        // dearer raises it; a group at least eight times the one that set it measures under the clock's step and over
        // more of the kind's data, and replaces it (a first pass that read 0 founds a cost of one step a pass)
        if (!known || per > known.per || count >= 8 * known.count) {
          cost.set(name, { per, count })
        } else if (recover.includes(name)) {
          // A single stall can make the larger group unreachable. Even after 32 consecutive
          // readings at an eighth of the cost, keep at least four times the measured cost.
          known.fast = per * 8 <= known.per ? (known.fast ?? 0) + 1 : 0
          if (known.fast === 32) {
            known.per /= 2
            known.fast = 0
          }
        }
        return
      }
      if (!known) {
        if (clean) cost.set(name, { per, count })
      } else if (count >= known.count && (clean || per > known.per)) cost.set(name, { per, count })
      else if (clean && per < known.per) cost.set(name, { per, count: known.count })
    },
    forget: (name) => { cost.delete(name) },
  }
}

/** Whether a card finishes the same work sooner whole or in pieces, by its own clock. The result must not depend on it.
 * Each call says how to send the next work (`pieces`) and takes the card's ms for one unit of it (`took`). Tell it only of
 * work that differs between the ways, else noise settles the question. Both ways are tried until each has `tries`
 * readings, then the lower median stays, whole if they are alike, and that `took` says true: a price learned during the
 * tries is of both ways and no longer holds. The order of the tries repeats no short pattern, since neighbouring parts of
 * a picture can cost very differently. Without the card's clock (`timed`) the work always goes whole. */
export const fasterOf = (timed: boolean, tries = 8) => {
  const whole: number[] = [], small: number[] = []
  const fixed = (pieces: boolean) => ({ pieces, settled: true, took: () => false })
  let sent = 0, kept = timed ? undefined : fixed(false)
  return (): Way => {
    if (kept) return kept
    let odd = 0
    for (let n = sent++; n; n >>= 1) odd ^= n & 1
    const pieces = odd === 1
    return {
      pieces,
      took: (ms: number) => {
        if (kept !== undefined) return false
        ;(pieces ? small : whole).push(ms)
        if (Math.min(whole.length, small.length) < tries) return false
        kept = fixed(median(small) < median(whole))
        return true
      },
    }
  }
}
export type FasterOf = ReturnType<typeof fasterOf>
/** A settled choice needs no further measurements of the work per dispatch. */
export type Way = { pieces: boolean, took: (ms: number) => boolean, settled?: boolean }

export type Timed = { ms: number, clean: boolean, gpu?: boolean }

/** What the pace is told a submit took. With the two timestamps (ns) of its one compute pass, the pass's own time on the
 * GPU: it does not depend on how late the page is nor on what was queued before it, so it is always clean. Each stamp is
 * cut down to a STEP, so a reading of k steps is a time under k + 1 steps: the pace is told k + 1, never 0. A reading
 * whose end lies before its begin tells nothing (undefined). Without timestamps, the page's clock (`wall`) with its own
 * rules. */
export const timeOf = (stamps: readonly [bigint, bigint] | undefined, wall: Timed): Timed | undefined => {
  if (!stamps) return wall
  const [begin, end] = stamps
  if (end < begin) return undefined
  return { ms: Number(end - begin) / 1e6 + STEP, clean: true, gpu: true }
}

/** Submits command buffers and measures each submit, awaited or not: from its submit (or the end of the submit before
 * it, when that came later) to its work done, which onSubmittedWorkDone gives in order. A submit is `clean` when none
 * of the ones before it was still running. The wall time holds the GPU's time and the wait, never less. */
export const clocked = (device: GPUDevice) => {
  let running = 0
  let previous = 0
  return (buffers: GPUCommandBuffer[]): Promise<Timed> => {
    const clean = running === 0
    running++
    const t0 = performance.now()
    device.queue.submit(buffers)
    return onSubmittedWorkDone(device.queue).then(() => {
      const t1 = performance.now()
      const ms = t1 - Math.max(t0, previous)
      previous = t1
      running--
      return { ms, clean }
    })
  }
}

export type Slot = {
  /** The timestampWrites of the submit's one compute pass. */
  writes: GPUComputePassTimestampWrites
  /** Encodes, after the pass, the resolve and the copy to the slot's buffer to map. */
  encode: (encoder: GPUCommandEncoder) => void
  /** Called once the submit is made: the two timestamps, once mapped. */
  read: () => Promise<[bigint, bigint]>
}

/** Reuse timestamp pairs in order. A live fit can reserve up to three adjacent
 * slots and map their times together. Keep every slot busy through unmapping. */
export const stamps = (device: GPUDevice, slots = 64, capacity = 1) => {
  const querySet = device.createQuerySet({ type: 'timestamp', count: 2 * slots })
  const resolved = device.createBuffer({ size: 256 * slots, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const reads = Array.from({ length: slots }, () => device.createBuffer({ size: 16 * capacity, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }))
  const pending: (Promise<void> | undefined)[] = Array.from({ length: slots })
  let next = 0
  const encode = (encoder: GPUCommandEncoder, first: number, count: number) => {
    // A resolve must start on a 256-byte boundary and stay within the query set.
    for (let done = 0; done < count;) {
      const at = (first + done) % slots
      const n = Math.min(count - done, slots - at)
      encoder.resolveQuerySet(querySet, 2 * at, 2 * n, resolved, 256 * at)
      encoder.copyBufferToBuffer(resolved, 256 * at, reads[first]!, 16 * done, 16 * n)
      done += n
    }
  }
  const pair = (data: BigUint64Array, i: number): [bigint, bigint] => [data[2 * i]!, data[2 * i + 1]!]
  const read = <T>(first: number, count: number, decode: (data: BigUint64Array) => T) => {
    const buffer = reads[first]!
    const bytes = 16 * count
    const values = mapAsync(buffer, device.queue, GPUMapMode.READ, 0, bytes).then(() => {
      try {
        return decode(new BigUint64Array(buffer.getMappedRange(0, bytes)))
      } finally {
        buffer.unmap()
      }
    })
    const release = () => {
      for (let i = 0; i < count; i++) pending[(first + i) % slots] = undefined
    }
    const done = values.then(release, release)
    for (let i = 0; i < count; i++) pending[(first + i) % slots] = done
    return values
  }
  const slotOf = (i: number): Slot => ({
    writes: { querySet, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 },
    encode: (encoder) => encode(encoder, i, 1),
    read: () => read(i, 1, (data) => pair(data, 0)),
  })
  /** Resolve consecutive slots from this pool. Call the returned reader once after submission. */
  const together = (encoder: GPUCommandEncoder, group: readonly Slot[]) => {
    const first = group[0]!.writes.beginningOfPassWriteIndex! / 2
    encode(encoder, first, group.length)
    // Release the mapping before delivering the separate pass times to the pacer.
    return () => read(first, group.length, data => data.slice())
      .then(data => group.map((_, i) => pair(data, i)))
  }
  const take = async (): Promise<Slot> => {
    const i = next
    next = (next + 1) % slots
    await pending[i]
    return slotOf(i)
  }
  /** The next slot at once, or none while it is still being read (a submit made without waiting goes untimed then). */
  const takeNow = (): Slot | undefined => {
    if (pending[next]) return undefined
    const i = next
    next = (next + 1) % slots
    return slotOf(i)
  }
  /** After the last submission, let outstanding reads unmap their slots before releasing the pool. */
  const destroy = async () => {
    await Promise.all(pending.filter((p) => p !== undefined))
    for (const b of reads) b.destroy()
    resolved.destroy()
    querySet.destroy()
  }
  return { take, takeNow, together, destroy }
}
