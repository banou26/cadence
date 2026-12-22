/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, it } from 'vite-plus/test'

import { ORDER_BANDS } from '../../src/analyse/shadow.ts'
import { AUTO_SHARE } from '../../src/gate/order.ts'
import { IDENTITY } from '../../src/host.ts'

// (bands1, 19 Dec 2026) The example player tells the owner what Auto requires of the independent motion, and warns
// when a Custom limit lets through more than Auto does. Both follow the library's bound: a shot Auto tries holds
// under AUTO_SHARE - ORDER_BANDS.share of the frame still or on a track of its own (under 3% since 22 Dec 2026). A
// Custom limit passes a share at or under it (src/stream/selection.ts), and lets a still graphic through that cannot be
// kept in place, which Auto refuses from IDENTITY up. So from there on a limit is looser than Auto in one way at least.
const EXAMPLE = join(import.meta.dirname, '..', '..', '..', 'examples', 'media-player')
const bound = +((AUTO_SHARE - (ORDER_BANDS.share ?? 0)) * 100).toPrecision(6)

it('the example player states Auto\'s bound on independent motion and warns where a limit is looser', () => {
  expect(bound).toBe(3)
  const checks = readFileSync(join(EXAMPLE, 'checks.tsx'), 'utf8')
  expect.soft(checks).toContain(`['independentPercent', 'Independent motion (%)', 'Auto (below ${bound}%)']`)
  expect.soft(checks).toContain(`(options.independentPercent ?? 0) >= ${100 * IDENTITY} `)
  expect(checks.match(/independentPercent/g)).toHaveLength(2)
  const readme = readFileSync(join(EXAMPLE, 'README.md'), 'utf8')
  expect.soft(readme.split('\n').find((line) => line.startsWith('| Independent motion |'))).toContain(`Auto requires below ${bound}%.`)
  expect(readme.match(/Auto requires/g)).toHaveLength(1)
})
