import type { Input } from '../gate/policy.ts'
import type { Fault, Reading, Readings } from './index.ts'

import { closes } from '../gate/drag.ts'
import { BARE, OFF, SEEN } from '../gate/policy.ts'
import { nearest } from './timeline.ts'

/** The slower grid needs complete reversal measurements. An untagged
 * fault at a whole drawing only holds that graphic in the original. */
export const pairsVerified = ({ faults, outputs }: Readings) =>
  !faults?.some(([k, , kind]) => kind === 'pair' || outputs[k]?.[0] !== 0)

/** The measurements that can affect any page setting, in the order of tools/record.py. A change
 * belongs to the source frame it ends. A faulty pair carries its words instead of contributing a score. */
export const packReadings = (count: number, tau: number | null, inputs: readonly Input[]): Readings => {
  const changes: [number, number, number][] = [], faults: Fault[] = []
  const n = (j: number) => nearest(inputs[j]!.t, count)
  let searched: boolean | undefined
  const outputs = inputs.map(({ t, counts: c, drag, edge, fault, pairFault }, k): Reading => {
    if ((t === Math.floor(t)) !== (c === undefined)) throw new Error(`record: counts disagree with the instant of output ${k}`)
    if (fault !== undefined) faults.push(pairFault || (drag && !c) ? [k, fault, 'pair'] : [k, fault])
    else if (drag) {
      if (!closes(n, k)) throw new Error(`record: no change closes at output ${k}`)
      if (drag[1]) changes.push([n(k - 1), drag[1], drag[0]])
    }
    const counts = c ? [c['made up'], c.moved, c.blob, c['stuck blob'], c['torn blob'], c['carried blob'], c['border blob']] : 0
    const bare = edge && edge.bare[0] > BARE ? edge.bare : 0
    const pieces: [number, number, number | null, number][] = []
    for (const p of edge?.pieces ?? []) {
      const fit = p.searched !== false
      if (searched !== undefined && searched !== fit) throw new Error('record: a mixture of searched and unsearched seams')
      searched = fit
      if (p.mismatch > SEEN * (tau ?? 0) && (!fit || (p.reading !== null && p.reading > OFF))) {
        pieces.push([p.side, p.depth, p.reading, p.mismatch])
      }
    }
    return bare || pieces.length ? [counts, bare, pieces] : [counts]
  })
  return { tau, outputs, changes, ...(faults.length && { faults }), ...(searched === false && { seam: 'unsearched' as const }) }
}
