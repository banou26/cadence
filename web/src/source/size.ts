import { H, W } from '../host.ts'

/** Pixel dimensions of one raster. The motion checks always use the reference grid. */
export type Size = { width: number, height: number }
export const REFERENCE: Size = { width: W, height: H }

/** Packed I420 has no row padding. Each chroma plane includes the last partial pair. */
export const i420Layout = ({ width, height }: Size, depth: 8 | 10 = 8) => {
  const stride = Math.ceil(width / 2)
  const rows = Math.ceil(height / 2)
  const u = width * height, v = u + stride * rows
  const bytes = (v + stride * rows) * (depth === 10 ? 2 : 1)
  // The complete picture must fit a WebGPU storage binding, including for a portable read.
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 ||
    width > 65535 || height > 65535 || bytes > 128 * 1024 * 1024) {
    throw new Error('Invalid video dimensions or decoded picture exceeds the 128 MiB upload limit.')
  }
  return { stride, rows, u, v, bytes }
}

/** The sample entry describes visible samples. Decoder padding and pixel aspect never change their layout. */
export const sourceSize = (config: VideoDecoderConfig): Size => ({
  width: config.codedWidth ?? W, height: config.codedHeight ?? H,
})

/** Expand the shorter axis for non-square pixels so no decoded samples are lost. */
export const squarePixels = (width: number, height: number, aspect: number) => {
  const displayAspectWidth = Math.max(width, Math.round(height * aspect))
  const displayAspectHeight = Math.max(height, Math.round(width / aspect))
  if (!(displayAspectWidth <= 65535 && displayAspectHeight <= 65535 && aspect > 0)) {
    throw new Error('Invalid video display dimensions.')
  }
  return displayAspectWidth === width && displayAspectHeight === height ? {} : { displayAspectWidth, displayAspectHeight }
}

/** Keep the presentation aspect, bounded by a 16-byte working pixel in one default WebGPU
 * storage binding and by the maximum texture side. Ordinary pictures up to UHD stay native. */
export const displaySize = (config: VideoDecoderConfig): Size => {
  const source = sourceSize(config)
  const w = config.displayAspectWidth ?? source.width, h = config.displayAspectHeight ?? source.height
  // When a reduction is necessary, aim for the UHD pixel count. An 8K
  // picture then has exact two-by-two footprints on all three planes.
  const pixels = w * h
  const scale = Math.min(8192 / Math.max(w, h), pixels <= 8388608 ? 1 : Math.sqrt(3840 * 2160 / pixels))
  return { width: Math.max(1, Math.floor(w * scale)), height: Math.max(1, Math.floor(h * scale)) }
}

/** Width in RGBA16 pixels of a WebGPU buffer row copied into a texture. */
export const rgbaPitch = (width: number) => Math.ceil(width / 32) * 32

/** One two-word texel holds the luma and chroma of each 2 by 2 cell, including partial edge cells. */
export const cellSize = (size: Size): Size => ({ width: Math.ceil(size.width / 2), height: Math.ceil(size.height / 2) })

/** Larger rasters use a shorter history and a longer preparation window. */
export const largePicture = (size: Size) => size.width * size.height > W * H

/** A raster drawn at twice its size or more on the target. Its fine detail is soft there, and is compared as such. */
export const smallPicture = (size: Size, target = REFERENCE) => size.width <= target.width && size.height <= target.height &&
  (2 * size.width <= target.width || 2 * size.height <= target.height)
