/// <reference types="node" />
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { build } from 'vite-plus'
import { describe, expect, it, vi } from 'vite-plus/test'

import { withoutComments } from '../library/vite.config.ts'
import { tokenize } from './wgsl/lint.ts'

const web = join(import.meta.dirname, '..')
const kernels = readdirSync(join(web, 'src/wgsl')).filter((name) => name.endsWith('.wgsl'))
  .map((name) => ({ name, text: readFileSync(join(web, 'src/wgsl', name), 'utf8') }))

describe('the kernels of the package', () => {
  it('keep every token on its line and lose every comment', () => {
    expect(kernels.length).toBeGreaterThan(30)
    for (const { name, text } of kernels) {
      const bare = withoutComments(text, name)
      expect(tokenize(bare), name).toEqual(tokenize(text))
      expect(bare.split('\n').length, name).toBe(text.split('\n').length)
      expect(bare, name).not.toContain('//')
    }
  })

  it.for([
    ['a // b\nc', 'a \nc'],
    ['a//b//c\n//\n///d\ne', 'a\n\n\ne'],
    ['a / b; // c / d\n', 'a / b; \n'],
    ['a // "b" \\\nc', 'a \nc'],
    ['a // b\r\nc', 'a \r\nc'],
    ['a // b\u2028c // d\vb // e\x85f', 'a \u2028c \vb \x85f'],
    ['a // b', 'a '],
  ] as const)('a comment ends where the line does: %j', ([text, bare]) => {
    expect(withoutComments(text, 'k.wgsl')).toBe(bare)
  })

  it.for(['a /* b */ c', 'a // b /* c\nd', '/*/ a'])('refuse a block comment: %j', (text) => {
    expect(() => withoutComments(text, 'k.wgsl')).toThrow('k.wgsl has a block comment')
  })

  // The arithmetic check rewrites kernel text while it runs. A device without a card keeps the texts it is given.
  it('take the same changes at run time with and without comments', async () => {
    const texts = async () => {
      const { exactOf, wordsCode } = await import('../src/link/exact.ts')
      const codes = [wordsCode('exact', 0), wordsCode('exact', 12345)]
      const device = {
        pushErrorScope: () => {},
        popErrorScope: async () => null,
        createShaderModule: ({ code }: { code: string }) => { codes.push(code); return { getCompilationInfo: async () => ({ messages: [] }) } },
        createComputePipelineAsync: async () => { throw new Error('no card') },
      } as unknown as GPUDevice
      for (const plain of [false, true, 'broken'] as const) {
        for (const cold of [0, 12345]) {
          await expect(exactOf({ device, uncaptured: [] } as never, plain, true, cold)).rejects.toThrow('no card')
        }
      }
      return codes
    }
    vi.resetModules()
    const full = await texts()
    vi.resetModules()
    for (const { name, text } of kernels) vi.doMock(`../src/wgsl/${name}?raw`, () => ({ default: withoutComments(text, name) }))
    const bare = await texts()
    expect(full.length).toBeGreaterThan(8)
    for (const code of full) expect(code).toContain('//')
    expect(bare).toEqual(full.map((code) => withoutComments(code, 'joined')))
  })
})

describe('the library build', () => {
  it('holds each kernel without its comments, and no blanks', async () => {
    const built = await build({ root: web, configFile: join(web, 'library/vite.config.ts'), logLevel: 'silent', build: { write: false } })
    const files = (Array.isArray(built) ? built : [built]).flatMap((b) => 'output' in b ? b.output : [])
    const code = (name: string) => files.flatMap((f) => f.type === 'chunk' && f.fileName === name ? [f.code] : []).join()
    const worker = code('worker.js')
    const comments = kernels.flatMap(({ text }) => text.match(/\/\/.{20,}/g) ?? [])
    expect(comments.length).toBeGreaterThan(500)
    expect(comments.filter((c) => worker.includes(c)).length).toBe(0)
    // levels.wgsl is only for the harness.
    expect(kernels.filter(({ name, text }) => !worker.includes(withoutComments(text, name))).map(({ name }) => name)).toEqual(['levels.wgsl'])
    expect(code('index.js').trim()).not.toContain('\n')
  })
})
