import { strict as assert } from 'node:assert'
import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'

// tests/reference/market-pan-masks.ts runs every driver in a fresh copy of the repo's shape, so a driver must read and
// write the tree it sits in. novel-wild.ts named the repo's own work folder, so a copy wrote the committed results.
const repo = fileURLToPath(new URL('..', import.meta.url))

test('novel-wild.ts in a copied tree writes that tree, not the repo it was copied from', () => {
  const root = mkdtempSync(`${tmpdir()}/novel-wild-`)
  try {
    mkdirSync(`${root}/tests/reference`, { recursive: true })
    cpSync(`${repo}tests/reference/novel-wild.ts`, `${root}/tests/reference/novel-wild.ts`)
    symlinkSync(`${repo}src`, `${root}/src`); symlinkSync(`${repo}node_modules`, `${root}/node_modules`); cpSync(`${repo}package.json`, `${root}/package.json`)
    const camera = `${root}/work/reference/market-pan/camera`
    mkdirSync(camera, { recursive: true })
    writeFileSync(`${camera}/atlas.json`, JSON.stringify({ x: 0, y: 0, width: 4, height: 4 }))
    writeFileSync(`${camera}/camera.json`, JSON.stringify({ positions: [{ dx: 0, dy: 0 }] }))
    // No stage: the driver makes its folders, reads the camera and stops.
    const run = spawnSync(process.execPath, ['--import', 'tsx', 'tests/reference/novel-wild.ts', 'none'], { cwd: root, encoding: 'utf8', env: { ...process.env, PICTURES: `${root}/pictures` } })
    assert.match(run.stderr, /stages: evidence, masks, layer/)
    assert.ok(existsSync(`${root}/work/reference/market-pan/novel/wildcard`), 'the copy made its own novel/wildcard folder')
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

// The compare exited 0 when fresh masks differed from the committed candidates (the repro review found 111 of 117
// differing masks followed by exit 0), so nothing built on it could fail. A tree linking every compared folder to the
// committed ones must pass, and the same tree with one byte of one committed file flipped must fail.
test('market-pan-masks.ts compare fails when a reproduced file differs, and passes when none does', () => {
  const committed = `${repo}work/reference/market-pan`, root = mkdtempSync(`${tmpdir()}/masks-compare-`)
  try {
    const tree = (name: string) => { const shot = `${root}/${name}/work/reference/market-pan`; mkdirSync(shot, { recursive: true }); return shot }
    const same = tree('same')
    symlinkSync(`${committed}/novel`, `${same}/novel`); symlinkSync(`${committed}/framed`, `${same}/framed`)
    const flipped = tree('flipped')
    mkdirSync(`${flipped}/novel/seg`, { recursive: true })
    symlinkSync(`${committed}/novel/wildcard`, `${flipped}/novel/wildcard`); symlinkSync(`${committed}/framed`, `${flipped}/framed`)
    for (const d of ['isnet540f', 'isnet720', 'w']) symlinkSync(`${committed}/novel/seg/${d}`, `${flipped}/novel/seg/${d}`)
    cpSync(`${committed}/novel/seg/roi.json`, `${flipped}/novel/seg/roi.json`)
    const bytes = readFileSync(`${committed}/novel/seg/union-count.bin`)
    bytes[0] ^= 1
    writeFileSync(`${flipped}/novel/seg/union-count.bin`, bytes)
    const compare = (name: string) => spawnSync(process.execPath, ['--import', 'tsx', 'tests/reference/market-pan-masks.ts', 'compare', `${root}/${name}`], { cwd: repo, encoding: 'utf8' })
    const pass = compare('same'), fail = compare('flipped')
    assert.equal(pass.status, 0, pass.stdout.slice(-400))
    assert.equal(fail.status, 1, fail.stdout.slice(-400))
    assert.match(fail.stdout, /FAILED: novel\/seg\/union-count\.bin/)
  } finally { rmSync(root, { recursive: true, force: true }) }
})

// The SAM tools the repro runs lived only under the untracked work folder, so a checkout could not reproduce SAM's
// masks. They are tracked in tests/reference/sam/ now, and discover_d2.py below its line of dashes must stay the
// version recovered byte for byte from the transcript that made d2 (the hash its header records).
test('the SAM tools the repro copies are in tests/, discover_d2.py still the version that made d2', () => {
  for (const tool of ['common.py', 'crops.py', 'discover_d2.py']) assert.ok(existsSync(`${repo}tests/reference/sam/${tool}`), tool)
  const text = readFileSync(`${repo}tests/reference/sam/discover_d2.py`, 'utf8')
  const recorded = text.match(/\(sha256 ([0-9a-f]{64})\)/)?.[1]
  const body = text.slice(text.indexOf('\n', text.search(/^# -{20,}$/m)) + 1)
  assert.equal(createHash('sha256').update(body).digest('hex'), recorded)
  assert.equal(recorded, 'd6a5ec09d28d022d893bbc32dcd7040957ef377819df8036f57eeb826e6f84f3')
  assert.match(readFileSync(`${repo}tests/reference/market-pan-masks.ts`, 'utf8'), /cpSync\(`\$\{root\}\/tests\/reference\/sam\/\$\{tool\}`/)
})
