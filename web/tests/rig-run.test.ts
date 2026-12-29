/// <reference types="node" />
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

// rig/run.sh's exit code, with stand-ins for the compositor, the dev server and Chrome. A run that was ended from outside
// said 0 until 24 December 2026, and a release check took it for passed.

const STANDINS: Record<string, string> = {
  weston: `require('node:net').createServer().listen(process.env.XDG_RUNTIME_DIR + '/' + process.argv.find((a) => a.startsWith('--socket=')).slice(9))`,
  vp: `require('node:http').createServer((_, r) => r.end()).listen(+process.argv[process.argv.indexOf('--port') + 1], '127.0.0.1')`,
  'google-chrome-stable': `const p = process.argv.find((a) => a.startsWith('--user-data-dir=')).slice(16)
if (process.env.RIG_SIMULATE === 'helper' && !process.env.BROWSER_CHILD) {
  const args = process.argv.slice(1)
  process.title = 'chrome --type=utility --user-data-dir=' + p
  require('node:child_process').spawn(process.execPath, args, { env: { ...process.env, BROWSER_CHILD: '1' } })
} else {
  if (process.env.RIG_SIMULATE === 'missing mute') process.title = 'chrome --user-data-dir=' + p
  require('node:fs').writeFileSync(process.env.CADENCE_OUT + '/browser.pid', String(process.pid))
  require('node:fs').writeFileSync(p + '/DevToolsActivePort', '9\\n/devtools')
}
setInterval(() => {}, 1000)`,
  niri: `console.log('[]')`,
  jq: `console.log(0)`,
  'nvidia-smi': '',
}

describe.skipIf(process.platform !== 'linux')('rig/run.sh', () => {
  let root: string
  beforeAll(() => {
    root = mkdtempSync(join(tmpdir(), 'cadence-rig-'))
    const bin = join(root, 'node_modules/.bin')
    mkdirSync(bin, { recursive: true })
    cpSync(resolve(import.meta.dirname, '../rig/run.sh'), join(root, 'rig/run.sh'))
    for (const [name, code] of Object.entries(STANDINS)) {
      writeFileSync(join(bin, name), `#!${process.execPath}\n${code}\n`)
      chmodSync(join(bin, name), 0o755)
    }
  })
  afterAll(() => { rmSync(root, { recursive: true, force: true }) })

  it.for([
    { name: 'a command that passes', command: 'exit 0', ended: false, code: 0 },
    { name: 'one that fails', command: 'exit 3', ended: false, code: 3 },
    { name: 'a helper with a lower PID and space-separated arguments', simulate: 'helper', ended: false, code: 37,
      command: 'test "$CADENCE_RIG_PID" = "$(cat "$CADENCE_OUT/browser.pid")" && exit 37' },
    { name: 'a browser missing its mute flag', command: 'exit 0', ended: false, code: 11, simulate: 'missing mute' },
    { name: 'a run that is ended from outside', command: 'sleep 60', ended: true, code: 130 },
  ])('$name: $code', { timeout: 60_000 }, async ({ command, ended, code, simulate }) => {
    const out = join(root, String(code))
    mkdirSync(out)
    const run = spawn('bash', [join(root, 'rig/run.sh'), 'bash', '-c', command], {
      env: { ...process.env, XDG_RUNTIME_DIR: out, CADENCE_OUT: out, CADENCE_WESTON: join(root, 'node_modules/.bin/weston'), CADENCE_HOLD: '',
        RIG_SIMULATE: simulate },
    })
    let said = ''
    run.stderr.on('data', (d) => { said += String(d) })
    const exit = once(run, 'exit')
    if (ended) {
      const started = () => existsSync(join(out, 'rig')) && readdirSync(join(out, 'rig')).some((d) => existsSync(join(out, 'rig', d, 'command.pgid')))
      while (run.exitCode === null && !started()) await new Promise((r) => setTimeout(r, 50))
      run.kill('SIGTERM')
    }
    expect((await exit)[0], said).toBe(code)
    if (simulate === 'helper') expect(said).toContain('command exit 37:')
    if (simulate === 'missing mute') expect(said).toContain('CHROME IS NOT MUTED')
    expect(said).toContain('left behind: none')
  })
})
