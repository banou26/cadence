import { afterEach, expect, it, vi } from 'vite-plus/test'

// The plain runner can never start a browser: the hardware projects exist only when rig/run.sh (`gpu`) or
// CADENCE_GPU_LOCAL=1 (`gpu-local`) asks for them.
const names = async () => {
  vi.resetModules()
  const config = (await import('../vite.config.ts')).default as { test: { projects: { test: { name: string, include: string[] } }[] } }
  return config.test.projects.map((p) => p.test.name)
}

afterEach(() => { vi.unstubAllEnvs() })

it('has the unit project alone unless a hardware project is asked for', async () => {
  vi.stubEnv('CADENCE_RIG_CDP', '')
  vi.stubEnv('CADENCE_GPU_LOCAL', '')
  expect(await names()).toEqual(['unit'])
  vi.stubEnv('CADENCE_GPU_LOCAL', '1')
  expect(await names()).toEqual(['unit', 'gpu-local'])
  vi.stubEnv('CADENCE_GPU_LOCAL', '')
  vi.stubEnv('CADENCE_RIG_CDP', 'http://127.0.0.1:1')
  expect(await names()).toEqual(['unit', 'gpu'])
})
