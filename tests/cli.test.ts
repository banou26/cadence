import assert from 'node:assert/strict'
import test from 'node:test'
import { parseCli } from '../src/cli.ts'

const defaults = {
  command: 'extract',
  source: 'work/shots/market-pan',
  output: 'test/out/layers-market-pan/diagnostics',
  analysisWidth: 640,
  video: true,
}

test('npm run extract without a source uses the existing market-pan shot', () => {
  assert.deepEqual(parseCli(['extract']), defaults)
})

test('an explicit source directory overrides only the default source', () => {
  assert.deepEqual(parseCli(['extract', 'work/shots/another scene']), {
    ...defaults, source: 'work/shots/another scene',
  })
})

test('extraction flags work with either an explicit or default source', () => {
  assert.deepEqual(parseCli(['extract', 'work/shots/example', '--out', 'existing/aligned', '--width', '320', '--no-video']), {
    command: 'extract', source: 'work/shots/example', output: 'existing/aligned', analysisWidth: 320, video: false,
  })
  assert.deepEqual(parseCli(['extract', '--out', 'existing/diagnostics', '--width=1280', '--no-video']), {
    ...defaults, output: 'existing/diagnostics', analysisWidth: 1280, video: false,
  })
})

test('no command and help requests return help without starting extraction', () => {
  for (const args of [[], ['--help'], ['-h'], ['extract', '--help'], ['extract', 'work/shots/example', '-h'], ['regions', '--help']]) {
    assert.equal(parseCli(args), null)
  }
})

test('unknown commands and extra source positionals are rejected', () => {
  for (const args of [['watch'], ['work/shots/market-pan'], ['extract', 'one', 'two'], ['extract', ''], ['regions', 'one', 'two'], ['regions', '']]) {
    assert.throws(() => parseCli(args))
  }
})

test('analysis width accepts the documented limits and rejects invalid values', () => {
  for (const width of [64, 1920]) {
    assert.equal(parseCli(['extract', '--width', String(width)])?.analysisWidth, width)
  }
  for (const width of ['0', '63', '1921', '-1', '640.5', 'NaN', 'Infinity', 'invalid']) {
    assert.throws(() => parseCli(['extract', '--width', width]))
  }
})

test('unknown flags, missing option values and malformed boolean flags are rejected', () => {
  for (const args of [['extract', '--unknown'], ['extract', '--width'], ['extract', '--out'], ['extract', '--no-video=false']]) {
    assert.throws(() => parseCli(args))
  }
})

test('npm run regions uses street-busy without changing extraction defaults', () => {
  assert.deepEqual(parseCli(['regions']), {
    ...defaults, command: 'regions', source: 'work/shots/street-busy',
  })
  assert.deepEqual(parseCli(['extract']), defaults)
})

test('regional analysis accepts the existing source and review flags', () => {
  assert.deepEqual(parseCli(['regions', 'work/shots/cart-parallax', '--out', 'existing/diagnostics', '--width', '480', '--no-video']), {
    command: 'regions', source: 'work/shots/cart-parallax', output: 'existing/diagnostics', analysisWidth: 480, video: false,
  })
  assert.deepEqual(parseCli(['regions', '--width=320']), {
    ...defaults, command: 'regions', source: 'work/shots/street-busy', analysisWidth: 320,
  })
  assert.throws(() => parseCli(['regions', '--width', 'invalid']))
})
