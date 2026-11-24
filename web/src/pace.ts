/** How long a submit may take, in ms. An integrated GPU's kernel resets its ring on a long one (a 4 s submit did here,
 * 2026-11-24), and the same GPU often draws the screen; 25 ms is a quarter of the 100 ms the engine allows itself. */
export const TARGET = 25

/** Cuts a run of passes into submits that each take about `target` ms on the device the engine was given, by what its
 * own submits measured there. Nothing in adapter.info decides it: a viewer's Chrome gives `type` only with
 * --enable-webgpu-developer-features. A kind of pass not yet measured goes out one at a time, each submit awaited; once
 * measured, a run of it goes out whole while the measure says it fits, so a fast device is never cut. */
export type Pace = {
  /** How many of the `left` passes of kind `name` the next submit holds: one while the kind is unmeasured. */
  size: (name: string, left: number) => number
  /** A submit of `count` passes of kind `name` took `ms`, from an idle queue (`clean`) or behind other submits. */
  took: (name: string, count: number, ms: number, clean: boolean) => void
}

// A kind's cost is a time a pass measured, latency included, so never under what a pass takes. A submit of at least as
// many passes as the one the cost came from replaces it (a device that slowed shows there); a smaller one may only
// lower it, since its wait weighs more on each pass (on a fast card a group of 3 would cut the next group of 359). A
// time read behind other submits can read short, down to nothing (the one before it resolved late, or both resolved
// in one turn of the page): it only raises a cost and never founds one, so a kind stays one pass a submit until a
// submit from an idle queue has measured it.
export const pacer = (target = TARGET): Pace => {
  const cost = new Map<string, { per: number, count: number }>()
  return {
    size: (name, left) => {
      const known = cost.get(name)
      return known ? Math.min(left, Math.max(1, Math.floor(target / known.per))) : 1
    },
    took: (name, count, ms, clean) => {
      const per = ms / count
      const known = cost.get(name)
      if (!known) {
        if (clean) cost.set(name, { per, count })
      } else if (count >= known.count && (clean || per > known.per)) cost.set(name, { per, count })
      else if (clean && per < known.per) cost.set(name, { per, count: known.count })
    },
  }
}

export type Timed = { ms: number, clean: boolean }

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
    return device.queue.onSubmittedWorkDone().then(() => {
      const t1 = performance.now()
      const ms = t1 - Math.max(t0, previous)
      previous = t1
      running--
      return { ms, clean }
    })
  }
}
