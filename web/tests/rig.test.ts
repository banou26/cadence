import { afterAll, expect, it } from 'vite-plus/test'

import { onBoth, POWERS } from './rig.ts'

const said: string[] = []
const passes = POWERS.map(() => Promise.withResolvers<void>())

onBoth('two checks', (power) => {
  it('the first waits until the other card is there too', async () => {
    said.push(`${power} 1`)
    passes[POWERS.indexOf(power)]!.resolve()
    await Promise.all(passes.map((p) => p.promise))
    said.push(`${power} 1 done`)
  })
  it('the second comes after the first', () => { said.push(`${power} 2`) })
})
onBoth('the next suite', (power) => {
  it('comes after both cards', () => { said.push(`next on ${power}`) })
})
onBoth('without what it needs', () => {
  it('does not run', () => { said.push('never') })
}, false)

afterAll(() => {
  for (const power of POWERS) expect(said.filter((s) => s.startsWith(power))).toEqual([`${power} 1`, `${power} 1 done`, `${power} 2`])
  expect(said).toHaveLength(8)
  expect(said.slice(6).sort()).toEqual(['next on default', 'next on low-power'])
})
