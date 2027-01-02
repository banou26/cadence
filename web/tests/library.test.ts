/// <reference types="node" />
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vite-plus/test'

import { withoutComments } from '../library/vite.config.ts'
import { compileLibrary, fastWorkerFor } from '../tools/fast-worker.ts'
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
      const { exactOf } = await import('../src/link/exact.ts')
      const codes: string[] = []
      const device = {
        pushErrorScope: () => {},
        popErrorScope: async () => null,
        createShaderModule: ({ code }: { code: string }) => { codes.push(code); return { getCompilationInfo: async () => ({ messages: [] }) } },
        createComputePipelineAsync: async () => { throw new Error('no card') },
      } as unknown as GPUDevice
      for (const plain of [false, true]) {
        await expect(exactOf({ device, uncaptured: [] } as never, plain)).rejects.toThrow('no card')
      }
      return codes
    }
    vi.resetModules()
    const full = await texts()
    vi.resetModules()
    for (const { name, text } of kernels) vi.doMock(`../src/wgsl/${name}?raw`, () => ({ default: withoutComments(text, name) }))
    const bare = await texts()
    expect(full).toHaveLength(2)
    for (const code of full) expect(code).toContain('//')
    expect(bare).toEqual(full.map((code) => withoutComments(code, 'joined')))
  })
})

describe('the library build', () => {
  const compile = async (mode: 'production' | 'fast') => {
    const { host, worker } = await compileLibrary(mode)
    const license = readFileSync(new URL('../LICENSE', import.meta.resolve('@banou/ponyfill/webgpu')), 'utf8')
    expect(worker.includes(license.trim())).toBe(true)
    const comments = kernels.flatMap(({ text }) => text.match(/\/\/.{20,}/g) ?? [])
    expect(comments.length).toBeGreaterThan(500)
    expect(comments.filter((c) => worker.includes(c)).length).toBe(0)
    expect(host.trim()).not.toContain('\n')
    return { host, worker }
  }

  it('rejects a different host, a missing worker or a duplicate of the regular worker', () => {
    const regular = { host: 'shared', worker: 'regular' }
    expect(() => fastWorkerFor(regular, { host: 'other', worker: 'fast' })).toThrow(/hosts differ/)
    expect(() => fastWorkerFor(regular, { host: 'shared', worker: '' })).toThrow(/distinct workers/)
    expect(() => fastWorkerFor(regular, regular)).toThrow(/distinct workers/)
  })

  it('shares one host and keeps each analysis engine in its own worker', async () => {
    const regular = await compile('production'), fast = await compile('fast')
    expect(fastWorkerFor(regular, fast) === fast.worker).toBe(true)
    for (const name of ['source/check', 'link/places']) {
      const encoded = readFileSync(join(web, 'src', name + '.wasm')).toString('base64')
      expect(regular.worker.includes(encoded), name).toBe(true)
      expect(fast.worker.includes(encoded), name).toBe(name === 'source/check')
    }
    for (const { name, text } of kernels) {
      const source = withoutComments(text, name)
      const experimental = name === 'fast.wgsl' || name === 'ext-cut.wgsl'
      expect(regular.worker.includes(source), name).toBe(!experimental)
      if (experimental) expect(fast.worker.includes(source), name).toBe(true)
      if (name === 'gate.wgsl' || name === 'drag.wgsl' || name === 'tracks.wgsl') {
        expect(fast.worker.includes(source), name).toBe(false)
      }
    }
  })
})
