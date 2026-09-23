import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import { setTimeout as delay } from 'node:timers/promises'
import { test } from 'node:test'
import { promisify } from 'node:util'
import { createRegionalPool, createWorkerPool } from '../src/regional-pool.ts'
import type { TestWorkerApi } from './regional-worker-fixture.ts'

const workerUrl = new URL('./regional-worker-fixture.ts', import.meta.url)

async function bounded<T>(promise: Promise<T>): Promise<T> {
  let timer: NodeJS.Timeout | undefined
  try {
    return await Promise.race([promise, new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error('Worker operation did not settle')), 5000)
    })])
  } finally { clearTimeout(timer) }
}

test('Osra pool runs separate threads, yields in input order and bounds read-ahead', async () => {
  const pool = createWorkerPool<TestWorkerApi>(workerUrl, 2)
  let started = 0, active = 0, peak = 0
  const iterator = pool.mapOrdered([0, 1, 2, 3, 4], async (api, index) => {
    started++; active++; peak = Math.max(peak, active)
    try { return await api.run(index, index === 0 ? 80 : 2) } finally { active-- }
  })
  try {
    const first = await bounded(iterator.next())
    assert.equal(first.value!.index, 0)
    await delay(30)
    assert.equal(started, 2, 'a paused consumer retains at most one result per worker')
    const values = [first.value!]
    for await (const value of iterator) values.push(value)
    assert.deepEqual(values.map(value => value.index), [0, 1, 2, 3, 4])
    assert.equal(new Set(values.map(value => value.threadId)).size, 2)
    assert.equal(peak, 2)
    const bytes = []
    for await (const value of pool.mapOrdered([0], api => api.bytes())) bytes.push(value)
    assert.deepEqual(bytes, [new Uint8Array([4, 5, 6])], 'the pool can be reused and Osra transfers typed arrays')
  } finally { await pool.close() }
})

test('a later job failure promptly rejects an earlier slow job and closes every worker', async () => {
  const pool = createWorkerPool<TestWorkerApi>(workerUrl, 2)
  try {
    const iterator = pool.mapOrdered([0, 1], async (api, index) => index ? api.fail() : api.run(index, 30_000))
    await assert.rejects(bounded(iterator.next()), /deliberate worker job failure/)
    await assert.rejects(pool.mapOrdered([0], api => api.run(0, 0)).next(), /closed/)
  } finally { await pool.close() }
})

test('unexpected worker exit rejects in-flight Osra calls instead of hanging', async () => {
  const pool = createWorkerPool<TestWorkerApi>(workerUrl, 1)
  try {
    await assert.rejects(bounded(pool.mapOrdered([0], api => api.exit()).next()), /exited unexpectedly \(17\)/)
  } finally { await pool.close() }
})

test('worker startup error and clean early exit both reject the handshake', async () => {
  for (const source of ['throw new Error("worker startup failed")', 'process.exit(0)']) {
    const pool = createWorkerPool<TestWorkerApi>(new URL(`data:text/javascript,${encodeURIComponent(source)}`), 1)
    try {
      await assert.rejects(bounded(pool.mapOrdered([0], api => api.run(0, 0)).next()), /startup failed|exited unexpectedly/)
    } finally { await pool.close() }
  }
})

test('closing and breaking an ordered iteration terminate pending work', async () => {
  const pool = createWorkerPool<TestWorkerApi>(workerUrl, 2)
  try {
    for await (const value of pool.mapOrdered([0, 1], (api, index) => api.run(index, index ? 30_000 : 0))) {
      assert.equal(value.index, 0)
      break
    }
    await assert.rejects(pool.mapOrdered([0], api => api.run(0, 0)).next(), /closed/)
    await bounded(pool.close())
  } finally { await pool.close() }
  const another = createWorkerPool<TestWorkerApi>(workerUrl, 1)
  const pending = another.mapOrdered([0], api => api.run(0, 30_000)).next()
  const rejected = assert.rejects(bounded(pending), /closed/)
  await another.close()
  await rejected
})

test('invalid sizes refuse before workers start, and simultaneous iterations refuse', async () => {
  for (const size of [0, -1, 1.5, 33, NaN]) assert.throws(() => createRegionalPool(size), /Worker count/)
  const pool = createWorkerPool<TestWorkerApi>(workerUrl, 1)
  try {
    const iterator = pool.mapOrdered([0], api => api.run(0, 0))
    await bounded(iterator.next())
    await assert.rejects(pool.mapOrdered([1], api => api.run(1, 0)).next(), /active iteration/)
    await iterator.return(undefined)
  } finally { await pool.close() }
})

test('module eval callers do not pass their input-type flag to file workers', async () => {
  const source = `
    import { createWorkerPool } from ${JSON.stringify(new URL('../src/regional-pool.ts', import.meta.url).href)}
    const pool = createWorkerPool(new URL(${JSON.stringify(workerUrl.href)}), 1)
    try {
      for await (const result of pool.mapOrdered([9], (api, index) => api.run(index, 0))) console.log(result.index)
    } finally { await pool.close() }
  `
  const { stdout } = await promisify(execFile)(process.execPath, ['--import', 'tsx', '--input-type=module', '--eval', source], { timeout: 5000 })
  assert.equal(stdout.trim(), '9')
})
