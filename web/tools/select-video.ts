/// <reference types="node" />
import type { Page } from 'playwright'
import { resolve } from 'node:path'

/** Select a local fixture. The rig runs Chrome on the same machine, but
 * Playwright treats CDP as remote and refuses transfers above 50 MiB. */
export const selectVideo = async (page: Page, file: string) => {
  const selector = 'input[type=file]'
  const input = page.locator(selector).first()
  const path = resolve(file)
  if (!process.env.CADENCE_RIG_CDP) return input.setInputFiles(path)
  await input.waitFor({ state: 'attached' })
  const session = await page.context().newCDPSession(page)
  try {
    const { root } = await session.send('DOM.getDocument', { depth: 0 })
    const { nodeId } = await session.send('DOM.querySelector', { nodeId: root.nodeId, selector })
    await session.send('DOM.setFileInputFiles', { nodeId, files: [path] })
  } finally { await session.detach() }
}
