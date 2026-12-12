import type { Record } from '../record/index.ts'

import { DEFAULT } from '../gate/policy.ts'
import { policyBack } from '../record/index.ts'

/** The tab's measured record, separate from the entries supplied by the reference. Only shots
 * the tab judged to the end are added. Gaps keep their source timing. */
export const measuredOf = ({ media, fpsIn, fpsOut }: Pick<Record, 'media' | 'fpsIn' | 'fpsOut'>): Record => ({
  kind: 'cadence-record', version: 2, made: { by: 'tab', commit: 'shadow', run: '' },
  media, fpsIn, fpsOut, attempts: 0, policy: policyBack(DEFAULT), shots: [],
})
