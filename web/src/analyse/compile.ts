import { allOf } from '../device.ts'
import { gatePipes } from '../gate/card.ts'
import { orderPipes } from '../gate/evidence.ts'
import { cardPipes } from '../link/card.ts'
import { trackPipes } from '../link/tracks.ts'
import { enginePipes } from '../render/index.ts'
import { scale16Of, units16 } from '../source/host.ts'
import { REFERENCE } from '../source/size.ts'

/** Ask for all that a live shot runs after its search, one stage after the other in the order it comes to them. Every
 * start and every far seek has a new device. The first shot there that may be a pan calls this as its linking begins:
 * the programs of its later stages are then made while the earlier ones wait for the card, and it is not kept waiting
 * at each of them (2.4 of its 8.6 s on an RTX 5090 beside other work). Not before: made beside the scan they slow it
 * down on a busy machine and cost the page refreshes of the screen, and most often no pan follows. */
export const compileAhead = async (device: GPUDevice) => {
  const unit16 = scale16Of(units16())
  const stages = [
    () => cardPipes(device, true),
    () => trackPipes(device, true),
    () => orderPipes(device, unit16),
    () => allOf({ engine: enginePipes(device, 'reference', REFERENCE), gate: gatePipes(device, 'reference', unit16, 'full') }),
  ]
  for (const stage of stages) {
    try { await stage() } catch { /* The shot that needs it asks again. */ }
  }
}
