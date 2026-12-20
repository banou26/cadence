// pin1: which of a page's stages are those of the shot a job asks for (tools/stages-shots.ts runs spanOf in the page).

/** What the page keeps of each run of the worker: its stages and its last plans. */
export type Kept = {
  stages: { run: number, seq: number, stage: string, text: string }[]
  plans: { run: number, decisions: { start: number, end: number, reason: string }[] } | null
}

export type Hashed = Pick<Kept, 'plans'> & { stages: (Kept['stages'][number] & { hash: string })[] }

/** Refusing to start the worker leaves the video original without judging the requested shot.
 * Such a result must fail the run and must not count as completed on a retry. */
export const measurementError = (record: {
  decision?: { converted: boolean, reason: string } | null
  originals?: { reason: string }[]
  stages?: { stage: string }[]
}, tap: boolean) => {
  const d = record.decision
  if (!d || typeof d.converted !== 'boolean' || d.reason === 'checking buffered pictures') {
    return record.originals?.at(-1)?.reason || 'No decision for the requested shot'
  }
  if (tap && !record.stages?.some((s) => s.stage === 'decision')) return 'Missing stage measurements'
}

/** Each occurrence of a stage for one complete shot, in computation order even when the hashes arrived out of order. */
export const hashesOf = (trace: Hashed, at: number, stage: string) => {
  const span = spanOf(trace, at, 0)
  if (!span || !('from' in span)) throw new Error('Missing stages for the requested shot')
  return trace.stages.filter((s) => s.run === span.run && s.seq >= span.from && s.seq <= span.to && s.stage === stage)
    .sort((a, b) => a.seq - b.seq).map((s) => s.hash)
}

/** The stages of the shot whose decision covers `at`: from its 'shot' stage to its 'decision' stage, once every stage up
 * to that one has arrived (false until then; `none` while no decision covers `at`). `count` in the answer: the shot's
 * frames as this build cut it. SELF-CONTAINED: the page runs its source text. */
export const spanOf = (s: Kept, at: number, count: number) => {
  const d = s.plans?.decisions.find((x) => x.start <= at && at < x.end)
  if (!d) return { none: true as const }
  const run = s.plans!.run
  const mine = s.stages.filter((r) => r.run === run).sort((x, y) => x.seq - y.seq)
  let found: { from: number, to: number, count: number } | undefined
  for (const r of mine) {
    if (r.stage !== 'shot') continue
    const shot = JSON.parse(r.text) as { a: number, count: number, start?: unknown, piece?: { core: number[] } }
    // the time of the shot's first frame is the decision's own start, whatever frames this build cut the shot at; a
    // build whose 'shot' stage has no time is matched by the job's frame count
    if (typeof shot.start === 'number' ? shot.start !== d.start : shot.count !== count) continue
    const first = shot.piece?.core[0] ?? shot.a
    const end = mine.find((x) => x.seq > r.seq && x.stage === 'decision' && (JSON.parse(x.text) as { first: number }).first === first)
    if (end && (JSON.parse(end.text) as { reason: string }).reason === d.reason) found = { from: r.seq, to: end.seq, count: shot.count }
  }
  if (!found) return false
  const have = new Set(mine.map((r) => r.seq))
  for (let q = 1; q <= found.to; q++) if (!have.has(q)) return false
  return { run, ...found }
}
