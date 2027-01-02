/// <reference types="node" />
import { execFileSync, spawn } from 'node:child_process'
import { once } from 'node:events'
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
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
  niri: `if (process.env.RIG_SIMULATE === 'early') {
  const fs = require('node:fs'), out = process.env.CADENCE_OUT
  if (!fs.existsSync(out + '/seen')) {
    const held = out + '/rig/' + fs.readdirSync(out + '/rig')[0] + '/held'
    fs.writeFileSync(process.env.CADENCE_HOLD, '')
    const clock = new Int32Array(new SharedArrayBuffer(4))
    for (let i = 0; i < 600 && !fs.existsSync(held); i++) Atomics.wait(clock, 0, 0, 25)
    if (fs.existsSync(held)) {
      fs.unlinkSync(process.env.CADENCE_HOLD)
      fs.writeFileSync(out + '/seen', '')
    }
  }
}
console.log('[]')`,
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
    const setsid = execFileSync('sh', ['-c', 'command -v setsid'], { encoding: 'utf8' }).trim()
    writeFileSync(join(bin, 'setsid'), `#!/bin/bash
if [[ ( $RIG_SIMULATE == starting || $RIG_SIMULATE == hold ) && $1 == bash ]]; then
  : > "$CADENCE_OUT/starting"
  # The runner is killed before its command has established a process group.
  for _ in {1..240}; do
    if [[ -e "$CADENCE_RIG_RESULTS/held" ]]; then
      sleep 0.4
      break
    fi
    kill -0 "$(cat "$CADENCE_OUT/browser.pid")" 2>/dev/null || break
    sleep 0.03
  done
fi
exec "${setsid}" "$@"
`)
    chmodSync(join(bin, 'setsid'), 0o755)
    for (const [name, code] of Object.entries(STANDINS)) {
      writeFileSync(join(bin, name), `#!${process.execPath}\n${code}\n`)
      chmodSync(join(bin, name), 0o755)
    }
  })
  afterAll(() => { rmSync(root, { recursive: true, force: true }) })

  type Case = { name: string, simulate?: string, ended: boolean, code: number, command: string }
  it.for<Case>([
    ...[false, true].map(ended => ({
      name: 'releases an inherited GPU lock after the first window check', simulate: ended ? 'stop' : 'pass', ended, code: ended ? 130 : 0,
      command: `for _ in {1..300}; do
  if grep -Fq 'window check (at-3s)' "$CADENCE_RIG_RESULTS/rig.txt"; then
    flock -n "$CADENCE_OUT/gpu.lock" true && exit 41
    ${ended ? 'touch "$CADENCE_OUT/running" && exec sleep 20' : 'exit 0'}
  fi
  sleep 0.04
done
exit 42`,
    })),
    { name: 'a command that passes', command: 'exit 0', ended: false, code: 0 },
    { name: 'one that fails', command: 'exit 3', ended: false, code: 3 },
    { name: 'a helper with a lower PID and space-separated arguments', simulate: 'helper', ended: false, code: 37,
      command: 'test "$CADENCE_RIG_PID" = "$(cat "$CADENCE_OUT/browser.pid")" && exit 37' },
    { name: 'a browser missing its mute flag', command: 'exit 0', ended: false, code: 11, simulate: 'missing mute' },
    { name: 'a run that is ended from outside', command: 'touch "$CADENCE_OUT/running" && sleep 20', ended: true, code: 130 },
    { name: 'a run that ends before the group exists', command: 'touch "$CADENCE_OUT/escaped"', simulate: 'starting', ended: true, code: 130 },
    { name: 'a hold before the group exists', command: 'touch "$CADENCE_OUT/escaped"', simulate: 'hold', ended: true, code: 13 },
    { name: 'a hold during the window check', command: 'touch "$CADENCE_OUT/escaped"', simulate: 'early', ended: false, code: 13 },
  ])('$name: $code', { timeout: 60_000 }, async ({ command, ended, code, simulate }) => {
    const out = join(root, simulate ?? String(code))
    mkdirSync(out)
    const hold = join(out, 'hold')
    const locked = simulate === 'stop' || simulate === 'pass'
    const lock = join(out, 'gpu.lock')
    const launch = locked ? ['flock', '-F', lock, 'bash'] : ['bash']
    const run = spawn(launch[0]!, [...launch.slice(1), join(root, 'rig/run.sh'), 'bash', '-c', command], {
      env: { ...process.env, XDG_RUNTIME_DIR: out, CADENCE_OUT: out, CADENCE_WESTON: join(root, 'node_modules/.bin/weston'), CADENCE_HOLD: simulate === 'hold' || simulate === 'early' ? hold : '',
        RIG_SIMULATE: simulate },
    })
    let said = ''
    run.stderr.on('data', (d) => { said += String(d) })
    const exit = once(run, 'exit')
    const mark = join(out, simulate === 'starting' || simulate === 'hold' ? 'starting' : 'running')
    if (ended) {
      for (let k = 0; k < 600 && run.exitCode === null && !existsSync(mark); k++) await new Promise(r => setTimeout(r, 25))
      if (simulate === 'hold') writeFileSync(hold, '')
      else run.kill('SIGTERM')
    }
    expect((await exit)[0], said).toBe(code)
    if (locked) {
      expect(said).toContain('window check (at-3s)')
      execFileSync('flock', ['-w', '1', lock, 'true'])
    }
    if (ended) expect(existsSync(mark), said).toBe(true)
    if (simulate === 'early') expect(existsSync(join(out, 'seen')), said).toBe(true)
    if (ended || simulate === 'early') expect(existsSync(join(out, 'escaped')), said).toBe(false)
    if (simulate === 'helper') expect(said).toContain('command exit 37:')
    if (simulate === 'missing mute') expect(said).toContain('CHROME IS NOT MUTED')
    expect(said).toContain('left behind: none')
  })
})
