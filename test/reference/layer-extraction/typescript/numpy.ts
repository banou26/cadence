/** NumPy file interchange for existing Cadence artifacts; computation stays in TypeScript. */
import { readFileSync, writeFileSync } from 'node:fs'
import { unzipSync, zipSync } from 'fflate'
import type { Pixels, Raster } from './wasm.ts'

/** A C-order numeric NumPy array with its original shape and dtype descriptor. */
export interface NpyArray { shape: number[]; data: Pixels | BigInt64Array | BigUint64Array; dtype: string }
/** Decode a numeric C-order .npy file. Object arrays and Fortran order are rejected. */
export function decodeNpy(bytes: Uint8Array): NpyArray {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  if (bytes[0] !== 0x93 || Buffer.from(bytes.subarray(1, 6)).toString() !== 'NUMPY') throw new Error('Invalid NPY magic')
  const major = bytes[6], offset = major === 1 ? 10 : 12
  if (![1, 2, 3].includes(major)) throw new Error('Unsupported NPY version')
  const length = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true)
  const header = Buffer.from(bytes.subarray(offset, offset + length)).toString('utf8')
  const dtype = /['"]descr['"]\s*:\s*['"]([^'"]+)['"]/.exec(header)?.[1]
  const shapeText = /['"]shape['"]\s*:\s*\(([^)]*)\)/.exec(header)?.[1]
  if (!dtype || shapeText === undefined || !/['"]fortran_order['"]\s*:\s*False/.test(header)) throw new Error('Numeric C-order NPY array required')
  const shape = shapeText.split(',').map(v => v.trim()).filter(Boolean).map(Number)
  if (shape.some(v => !Number.isSafeInteger(v) || v < 0)) throw new RangeError('Invalid NPY shape')
  const count = shape.reduce((a, b) => a * b, 1), size = Number(dtype.slice(2)), kind = dtype.slice(1)
  const dataSize = dtype[1] === 'U' ? size * 4 : size
  if (!Number.isSafeInteger(count) || offset + length + count * dataSize !== bytes.length) throw new Error('NPY payload does not match shape')
  const raw = bytes.slice(offset + length)
  if (dtype.startsWith('>') && dataSize > 1) for (let i = 0; i < raw.length; i += dataSize) raw.subarray(i, i + dataSize).reverse()
  const data = kind === 'u1' || kind === 'b1' ? raw : kind === 'u2' ? new Uint16Array(raw.buffer)
    : kind === 'i4' ? new Int32Array(raw.buffer) : kind === 'f4' ? new Float32Array(raw.buffer)
    : kind === 'f8' ? new Float64Array(raw.buffer) : kind === 'i8' ? new BigInt64Array(raw.buffer)
    : kind === 'u8' ? new BigUint64Array(raw.buffer) : undefined
  if (!data) throw new Error(`Unsupported numeric dtype ${dtype}`)
  return { shape, data, dtype }
}
/** Encode a numeric C-order array as NPY v1, retaining bool versus uint8 descriptors. */
export function encodeNpy(array: NpyArray): Uint8Array {
  const count = array.shape.reduce((a, b) => a * b, 1)
  if (count !== array.data.length) throw new RangeError('NPY shape does not match data')
  const shape = array.shape.length ? `${array.shape.join(', ')}${array.shape.length === 1 ? ',' : ''}` : ''
  let header = `{'descr': '${array.dtype}', 'fortran_order': False, 'shape': (${shape}), }`
  header += ' '.repeat((64 - (10 + header.length + 1) % 64) % 64) + '\n'
  const out = new Uint8Array(10 + header.length + array.data.byteLength)
  out.set([0x93, 78, 85, 77, 80, 89, 1, 0]); new DataView(out.buffer).setUint16(8, header.length, true)
  out.set(Buffer.from(header), 10); out.set(new Uint8Array(array.data.buffer, array.data.byteOffset, array.data.byteLength), 10 + header.length)
  return out
}
/** Read selected numeric arrays from an existing NPZ archive; unrequested metadata is left untouched. */
export function readNpz(path: string, names?: readonly string[]): Record<string, NpyArray> {
  const files = unzipSync(readFileSync(path), { filter: entry => !names || names.includes(entry.name.replace(/\.npy$/, '')) })
  return Object.fromEntries(Object.entries(files).map(([name, data]) => [name.replace(/\.npy$/, ''), decodeNpy(data)]))
}
/** Write compressed NPZ arrays readable by NumPy without pickle support. */
export function writeNpz(path: string, arrays: Record<string, NpyArray>): void {
  writeFileSync(path, zipSync(Object.fromEntries(Object.entries(arrays).map(([name, a]) => [`${name}.npy`, encodeNpy(a)]))))
}
/** Describe a 2D or interleaved 3D raster for NumPy interchange. */
export function asNpy(image: Raster, bool = false): NpyArray {
  const dtype = image.data instanceof Uint8Array ? bool ? '|b1' : '|u1' : image.data instanceof Uint16Array ? '<u2'
    : image.data instanceof Int32Array ? '<i4' : image.data instanceof Float32Array ? '<f4' : '<f8'
  return { shape: image.channels === 1 ? [image.rows, image.cols] : [image.rows, image.cols, image.channels], data: image.data, dtype }
}
/** Interpret a numeric 2D/3D array as a raster without copying. */
export function asRaster(array: NpyArray): Raster {
  if (![2, 3].includes(array.shape.length) || array.data instanceof BigInt64Array || array.data instanceof BigUint64Array) throw new Error('2D or 3D numeric raster required')
  return { rows: array.shape[0], cols: array.shape[1], channels: array.shape[2] ?? 1, data: array.data }
}
