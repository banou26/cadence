import { expect, it, vi } from 'vite-plus/test'
import { medianOf } from '../../src/gate/order.ts'

const sorted = (values: Float32Array, n: number) => {
  if (n === 0) return 0
  const copy = values.slice(0, n).sort()
  return (copy[(n - 1) >> 1]! + copy[n >> 1]!) / 2
}

it('selects the middle residuals without sorting the full match list or moving the points', () => {
  const values = Float32Array.from({ length: 1020 }, (_, i) => ((i * 1723) % 107) / 13)
  const original = values.slice()
  const even = sorted(values, 1020)
  const odd = sorted(values, 1019)
  const sort = vi.spyOn(Float32Array.prototype, 'sort')
  try {
    const a = medianOf(values, 1020)
    const b = medianOf(values, 1019)
    expect(sort).not.toHaveBeenCalled()
    expect(a).toBe(even)
    expect(b).toBe(odd)
  } finally {
    sort.mockRestore()
  }
  expect(values).toEqual(original)
})

it('matches a typed sort for even and odd prefixes with ties, signed zeros and nonfinite values', () => {
  const values = [
    Float32Array.from({ length: 129 }, (_, i) => 127 - i),
    Float32Array.from({ length: 129 }, (_, i) => i % 5 ? 1 : -2),
    Float32Array.from({ length: 129 }, (_, i) => i % 2 ? 0 : -0),
    Float32Array.from({ length: 129 }, (_, i) => [Infinity, 1, NaN, -Infinity, -0.25, 0.75][i % 6]!),
    Float32Array.from({ length: 129 }, (_, i) => ((i * 253) % 113) - 55),
  ]
  for (const data of values) {
    const original = data.slice()
    for (let n = 0; n <= data.length; n++) expect(medianOf(data, n)).toBe(sorted(data, n))
    expect(data).toEqual(original)
  }
})
