import { afterEach, beforeEach, expect, it, vi } from 'vite-plus/test'

import { golden } from '../harness/golden.ts'

// The reader of the reference's files asks for blocks of 64 MiB: what lies across two of them, and what ends with one.

const BLOCK = 2 ** 26
const files: Record<string, Uint8Array> = { long: new Uint8Array(BLOCK + 10), full: new Uint8Array(BLOCK) }
files.long!.set([1, 2, 3, 4, 5, 6, 7, 8], BLOCK - 4)
files.full![BLOCK - 1] = 9
const asked: string[] = []

beforeEach(() => {
  vi.stubGlobal('fetch', async (url: string, { headers }: { headers: { Range: string } }) => {
    const file = files[url.replace('/golden/', '')], [a, b] = headers.Range.match(/\d+/g)!.map(Number)
    asked.push(`${url} ${a! / BLOCK}`)
    if (!file) return new Response('missing', { status: 404 })
    return a! >= file.length ? new Response(null, { status: 416 }) : new Response(file.slice(a, b! + 1), { status: 206 })
  })
})
afterEach(() => vi.unstubAllGlobals())

it('gives bytes that lie across two blocks, and asks for a block once', async () => {
  expect([...new Uint8Array(await golden('long', BLOCK - 4, 8))]).toEqual([1, 2, 3, 4, 5, 6, 7, 8])
  expect([...new Uint8Array(await golden('long', BLOCK, 2))]).toEqual([5, 6])
  expect(asked).toEqual(['/golden/long 0', '/golden/long 1'])
})

it('gives a whole file, also one that ends with a block', async () => {
  expect((await golden('long')).byteLength).toBe(BLOCK + 10)
  const full = new Uint8Array(await golden('full'))
  expect([full.length, full[BLOCK - 1]]).toEqual([BLOCK, 9])
})

it('refuses bytes past the end and a file that is missing', async () => {
  await expect(golden('long', BLOCK + 5, 8)).rejects.toThrow('long: 5 bytes for 8')
  await expect(golden('none')).rejects.toThrow('none: 404 missing')
})
