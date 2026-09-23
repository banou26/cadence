import {
  CV_8UC3, FONT_HERSHEY_SIMPLEX, LINE_AA, arrowedLine, getTextSize,
  line, matFromArray, putText, rectangle,
} from '@banou/opencv-wasm'
import type { Mat, Scalar } from '@banou/opencv-wasm'
import type { DrawingEvent, MotionCell } from './regional-types.ts'
import type { SourceFrame } from './types.ts'

export type RegionalObservation = {
  id: number
  cells: number[]
  dx: number
  dy: number
  event?: DrawingEvent
  status?: string
  regionIds?: number[]
}

const palette: Scalar[] = [
  [220, 150, 70, 0], [90, 195, 105, 0], [95, 105, 235, 0], [75, 205, 235, 0],
  [205, 115, 215, 0], [205, 200, 75, 0], [125, 160, 240, 0], [220, 170, 165, 0],
]
const white: Scalar = [240, 240, 240, 0]
const gray: Scalar = [165, 165, 165, 0]
const dark: Scalar = [24, 24, 24, 0]
const footerHeight = 96

function colorFor(id: number, history: boolean): Scalar {
  if (!history) return palette[id % palette.length]
  // Same family-ID hue convention as the editor; OpenCV uses BGR here.
  const hue = (id * .61803398875) % 1 * 6, fraction = hue - Math.floor(hue)
  const a = Math.round(220 * (1 - fraction)) + 35, b = Math.round(220 * fraction) + 35
  const rgb = [[255, b, 35], [a, 255, 35], [35, 255, b], [35, a, 255], [b, 35, 255], [255, 35, a]][Math.floor(hue) % 6]
  return [rgb[2], rgb[1], rgb[0], 0]
}
function unavailable(observation: RegionalObservation): boolean {
  return ['occluded', 'ambiguous', 'unobserved'].includes(observation.status ?? '')
}

function textWidth(text: string, scale: number): number {
  return getTextSize(text, FONT_HERSHEY_SIMPLEX, scale, 1).value.width
}

function fittedText(image: Mat, text: string, x: number, y: number, available: number, scale = .5, color = white): void {
  if (available < 8) return
  let display = text
  if (textWidth(display, scale) > available) {
    while (display.length && textWidth(`${display}...`, scale) > available) display = display.slice(0, -1)
    display = display ? `${display}...` : ''
  }
  if (display) putText(image, display, { x, y }, FONT_HERSHEY_SIMPLEX, scale, color, 1, LINE_AA)
}

/** Source-frame support coordinates, not interpolated imagery or verified layer silhouettes.
 * The caller initializes OpenCV. Cells and forward dx/dy are in analysis pixels.
 */
export function renderRegionalReview(
  frame: SourceFrame,
  analysisWidth: number,
  analysisHeight: number,
  cells: MotionCell[],
  observations: RegionalObservation[],
  frameIndex: number,
  mode: 'regions' | 'motion-history' = 'regions',
): { width: number; height: number; data: Uint8Array } {
  const history = mode === 'motion-history'
  if (![frame.width, frame.height, analysisWidth, analysisHeight].every(value => Number.isSafeInteger(value) && value > 0)
    || frame.width < 32 || frame.height < 32 || frame.data.length !== frame.width * frame.height * 3
    || !Number.isSafeInteger(frameIndex) || frameIndex < 0) throw new RangeError('Invalid review frame geometry or index')
  for (const cell of cells) {
    if (![cell.x, cell.y, cell.width, cell.height].every(Number.isFinite)
      || cell.x < 0 || cell.y < 0 || cell.width <= 0 || cell.height <= 0
      || cell.x + cell.width > analysisWidth || cell.y + cell.height > analysisHeight) {
      throw new RangeError('Motion cells must lie inside the analysis frame')
    }
  }
  const ordered = [...observations].sort((a, b) => a.id - b.id)
  const ids = new Set<number>()
  for (const observation of ordered) {
    if (!Number.isSafeInteger(observation.id) || observation.id < 0 || ids.has(observation.id)) throw new RangeError('Group IDs must be distinct nonnegative integers')
    ids.add(observation.id)
    if (observation.cells.some(index => !Number.isInteger(index) || index < 0 || index >= cells.length)) {
      throw new RangeError('Group support references an invalid motion cell')
    }
  }
  const sx = frame.width / analysisWidth, sy = frame.height / analysisHeight
  const original = Uint8Array.from(frame.data, value => Math.round(value / 257))
  const overlay = original.slice()
  const owner = new Int32Array(cells.length).fill(-1)
  for (const [group, observation] of ordered.entries()) {
    if (unavailable(observation)) continue
    for (const index of new Set(observation.cells)) {
      if (owner[index] >= 0 && owner[index] !== group) owner[index] = -2
      else if (owner[index] !== -2) owner[index] = group
    }
  }
  const supported = (index: number) => {
    const cell = cells[index]
    return owner[index] >= 0 && cell.coherent && cell.accepted > 0 && cell.coverage > 0
      && cell.dx !== null && cell.dy !== null && Number.isFinite(cell.dx) && Number.isFinite(cell.dy)
  }
  const edges = new Map<string, { group: number; count: number; a: [number, number]; b: [number, number] }>()
  const addEdge = (key: string, group: number, a: [number, number], b: [number, number]) => {
    const existing = edges.get(key)
    if (existing) {
      if (existing.group !== group) existing.group = -1
      existing.count++
    } else edges.set(key, { group, count: 1, a, b })
  }
  const unknown: number[] = []
  for (const [index, cell] of cells.entries()) {
    if (!supported(index)) { unknown.push(index); continue }
    const group = owner[index], color = colorFor(ordered[group].id, history)
    const left = Math.floor(cell.x * sx), top = Math.floor(cell.y * sy)
    const right = Math.min(frame.width, Math.ceil((cell.x + cell.width) * sx))
    const bottom = Math.min(frame.height, Math.ceil((cell.y + cell.height) * sy))
    for (let y = top; y < bottom; y++) for (let x = left; x < right; x++) {
      const p = (y * frame.width + x) * 3
      for (let c = 0; c < 3; c++) overlay[p + c] = Math.round(original[p + c] * .89 + color[c] * .11)
    }
    const x1 = cell.x + cell.width, y1 = cell.y + cell.height
    addEdge(`v:${cell.x}:${cell.y}:${cell.height}`, group, [cell.x, cell.y], [cell.x, y1])
    addEdge(`v:${x1}:${cell.y}:${cell.height}`, group, [x1, cell.y], [x1, y1])
    addEdge(`h:${cell.x}:${cell.y}:${cell.width}`, group, [cell.x, cell.y], [x1, cell.y])
    addEdge(`h:${cell.x}:${y1}:${cell.width}`, group, [cell.x, y1], [x1, y1])
  }
  using image = matFromArray(frame.height, frame.width, CV_8UC3, overlay)
  const point = (x: number, y: number) => ({
    x: Math.max(0, Math.min(frame.width - 1, Math.round(x))),
    y: Math.max(0, Math.min(frame.height - 1, Math.round(y))),
  })
  for (const edge of edges.values()) {
    if (edge.count > 1 && edge.group >= 0) continue
    line(image, point(edge.a[0] * sx, edge.a[1] * sy), point(edge.b[0] * sx, edge.b[1] * sy),
      edge.group < 0 ? gray : colorFor(ordered[edge.group].id, history), 1, LINE_AA)
  }
  for (let i = 0; i < unknown.length; i += Math.max(1, Math.ceil(unknown.length / 48))) {
    const cell = cells[unknown[i]]
    const x = (cell.x + cell.width / 2) * sx, y = (cell.y + cell.height / 2) * sy
    line(image, point(x - 2, y - 2), point(x + 2, y + 2), gray, 1, LINE_AA)
    line(image, point(x - 2, y + 2), point(x + 2, y - 2), gray, 1, LINE_AA)
  }
  const labelBounds: { left: number; top: number; right: number; bottom: number }[] = []
  for (const [group, observation] of ordered.entries()) {
    const support = [...new Set(observation.cells)].filter(index => supported(index) && owner[index] === group)
    if (!support.length) continue
    let x = 0, y = 0
    for (const index of support) { x += cells[index].x + cells[index].width / 2; y += cells[index].y + cells[index].height / 2 }
    x /= support.length; y /= support.length
    support.sort((a, b) => Math.hypot(cells[a].x + cells[a].width / 2 - x, cells[a].y + cells[a].height / 2 - y)
      - Math.hypot(cells[b].x + cells[b].width / 2 - x, cells[b].y + cells[b].height / 2 - y) || a - b)
    const anchor = cells[support[0]]
    const start = point((anchor.x + anchor.width / 2) * sx, (anchor.y + anchor.height / 2) * sy)
    const dx = observation.dx * sx, dy = observation.dy * sy
    if (Number.isFinite(dx) && Number.isFinite(dy) && Math.hypot(dx, dy) >= 2) {
      arrowedLine(image, start, point(start.x + dx, start.y + dy), colorFor(observation.id, history), 2, LINE_AA, 0, .25)
    }
    const labelScale = frame.width >= 640 ? .65 : .45
    const label = `#${observation.id}`, w = textWidth(label, labelScale) + 6
    const left = Math.max(0, Math.min(frame.width - w - 1, start.x + 3))
    const top = Math.max(0, Math.min(frame.height - 24, start.y - 25))
    const box = { left, top, right: left + w, bottom: top + 22 }
    if (w >= frame.width || labelBounds.some(old => box.left < old.right && box.right > old.left && box.top < old.bottom && box.bottom > old.top)) continue
    rectangle(image, { x: left, y: top }, { x: box.right, y: box.bottom }, dark, -1)
    putText(image, label, { x: left + 3, y: top + 16 }, FONT_HERSHEY_SIMPLEX, labelScale, white, 1, LINE_AA)
    labelBounds.push(box)
  }
  const right = image.data.slice()
  const width = frame.width * 2, pictureHeight = frame.height + frame.height % 2
  const height = pictureHeight + footerHeight
  const pixels = new Uint8Array(width * height * 3).fill(24)
  for (let y = 0; y < frame.height; y++) {
    pixels.set(original.subarray(y * frame.width * 3, (y + 1) * frame.width * 3), y * width * 3)
    pixels.set(right.subarray(y * frame.width * 3, (y + 1) * frame.width * 3), (y * width + frame.width) * 3)
  }
  using result = matFromArray(height, width, CV_8UC3, pixels)
  const small = frame.width < 320, font = small ? .38 : .7
  fittedText(result, small ? 'Original' : `Original | frame ${frameIndex}`, 6, pictureHeight + 19, frame.width - 12, font)
  const cellSize = cells.length ? Math.max(...cells.map(cell => Math.max(cell.width, cell.height))) : 0
  const heading = history ? 'Motion-history families' : 'Rough motion groups'
  fittedText(result, small ? (history ? 'Families' : 'Groups') : `${heading} | analysis ${analysisWidth}x${analysisHeight}, cells ${cellSize} px`,
    frame.width + 6, pictureHeight + 19, frame.width - 12, font)
  let legendX = 7, row = 0, shown = 0
  const totals = { held: 0, changed: 0, unknown: 0 }
  for (const observation of ordered) {
    const state = unavailable(observation) ? 'unknown' : observation.event?.status ?? 'unknown'
    totals[state]++
    const label = history ? `#${observation.id}: ${observation.regionIds?.length ?? 0} regions`
      : `#${observation.id} ${unavailable(observation) ? observation.status : state}`
    const space = textWidth(label, font) + 20
    if (legendX + space > width - 5) { row++; legendX = 7 }
    if (row > 1 || space > width - 12) continue
    rectangle(result, { x: legendX, y: pictureHeight + 34 + row * 20 }, { x: legendX + 5, y: pictureHeight + 42 + row * 20 },
      unavailable(observation) ? gray : colorFor(observation.id, history), -1)
    fittedText(result, label, legendX + 9, pictureHeight + 43 + row * 20, space - 12, font)
    legendX += space
    shown++
  }
  const localRegions = ordered.reduce((sum, observation) => sum + (observation.regionIds?.length ?? 0), 0)
  const summary = history ? (small ? `F${frameIndex} R${localRegions} M${ordered.length}`
    : `Visible regions ${localRegions} -> motion families ${ordered.length} | unsupported cells ${unknown.length}/${cells.length} | Shared motion, not verified layers`)
    : small ? `F${frameIndex} H${totals.held} C${totals.changed} ?${totals.unknown}`
    : `Held ${totals.held} | changed ${totals.changed} | unknown ${totals.unknown} | unsupported cells ${unknown.length}/${cells.length}${shown < ordered.length ? ` | ${ordered.length - shown} more groups` : ''}`
  fittedText(result, summary, 7, pictureHeight + 85, width - 14, font)
  return { width, height, data: result.data.slice() }
}
