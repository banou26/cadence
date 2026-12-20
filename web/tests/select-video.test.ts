/// <reference types="node" />
import type { Page } from 'playwright'
import { resolve } from 'node:path'
import { afterEach, expect, it, vi } from 'vite-plus/test'
import { selectVideo } from '../tools/select-video.ts'

afterEach(() => vi.unstubAllEnvs())

it.for(['local', 'rig', 'refusal'])('selects the original file without copying its bytes over CDP (%s)', async (mode) => {
  vi.stubEnv('CADENCE_RIG_CDP', mode === 'local' ? undefined : 'http://127.0.0.1:1234')
  const file = 'fixtures/[SD] a clip.mkv'
  const setInputFiles = vi.fn(), waitFor = vi.fn(), detach = vi.fn()
  const send = vi.fn(async (method: string) => {
    if (method === 'DOM.getDocument') return { root: { nodeId: 17 } }
    if (method === 'DOM.querySelector') return { nodeId: 23 }
    if (mode === 'refusal') throw new Error('File refused')
  })
  const page = {
    locator: () => ({ first: () => ({ setInputFiles, waitFor }) }),
    context: () => ({ newCDPSession: async () => ({ send, detach }) }),
  } as unknown as Page
  const selected = selectVideo(page, file)
  if (mode === 'refusal') await expect(selected).rejects.toThrow('File refused')
  else await selected
  if (mode === 'local') {
    expect(setInputFiles).toHaveBeenCalledExactlyOnceWith(resolve(file))
    expect(send).not.toHaveBeenCalled()
    return
  }
  expect(setInputFiles).not.toHaveBeenCalled()
  expect(waitFor).toHaveBeenCalledWith({ state: 'attached' })
  expect(send).toHaveBeenCalledWith('DOM.querySelector', { nodeId: 17, selector: 'input[type=file]' })
  expect(send).toHaveBeenCalledWith('DOM.setFileInputFiles', { nodeId: 23, files: [resolve(file)] })
  expect(detach).toHaveBeenCalledOnce()
})
