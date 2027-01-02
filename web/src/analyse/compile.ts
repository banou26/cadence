import { allOf } from '../device.ts'
import { gatePipes } from '../gate/card.ts'
import { orderPipes } from '../gate/evidence.ts'
import { cardPipes } from '../link/card.ts'
import { trackPipes } from '../link/tracks.ts'
import { enginePipes } from '../render/index.ts'
import { scoutPipes } from '../scout/index.ts'
import { scale16Of, units16 } from '../source/host.ts'
import { cutInputPipe } from '../source/i420.ts'
import { REFERENCE, type Size } from '../source/size.ts'
import { cutPipes } from './cuts-gpu.ts'

/** Request only programs the live scan needs, using the device's shared compiler limit. */
export const compileScan = async (device: GPUDevice, size: Size, depth?: 8 | 10, fast = false) => {
  await Promise.all([cutPipes(device, 'planes'), fast ? undefined : scoutPipes(device), cutInputPipe(device, size, depth)])
}

/** Compile the common cuts while texture support is pending. A prefix
 * or fallback can still request the plane program when its reader opens. */
export const compileTextureScan = async (
  device: GPUDevice, size: Size, depth: 8 | 10 | undefined, support: Promise<VideoDecoderConfig | undefined>, signal?: AbortSignal,
) => {
  const cuts = cutPipes(device, 'planes')
  const input = support.catch(() => undefined).then(config =>
    config || signal?.aborted ? undefined : cutInputPipe(device, size, depth))
  await Promise.all([cuts, input])
}

/** Ask for all that a live shot runs after its search, one stage after the other in the order it comes to them. Every
 * start and every far seek has a new device. The first shot there that may be a pan calls this as its linking begins:
 * the programs of its later stages are then made while the earlier ones wait for the card, and it is not kept waiting
 * at each of them (2.4 of its 8.6 s on an RTX 5090 beside other work). Not before: made beside the scan they slow it
 * down on a busy machine and cost the page refreshes of the screen, and most often no pan follows. */
export const compileAhead = async (device: GPUDevice) => {
  const unit16 = scale16Of(units16())
  const stages = [
    () => cardPipes(device, true, false),
    () => trackPipes(device, true),
    () => orderPipes(device, unit16),
    () => allOf({ engine: enginePipes(device, 'reference', REFERENCE), gate: gatePipes(device, 'reference', unit16, 'full') }),
  ]
  for (const stage of stages) {
    try { await stage() } catch { /* The shot that needs it asks again. */ }
  }
}
