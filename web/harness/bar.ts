// The cut finder's bar (cuts1, step 4): a file's frames as a bar, the reference's cuts as ticks above it and the tab's
// below, every cut found on one side only marked and listed with its scores on both sides, and the counts. Its data:
// /golden/cuts/tab-<name>.json (what harness/cuts.ts `cutsTab` posted, copied there) and the run's scan
// (/golden/cuts/scan-<run>/pairs.json, web/tools/analysis.py scan).

type Tab = { file: string, from: number, to: number, columns: string[], rows: (number | boolean | null)[][], cuts: number[], refused: [number, number][] }
type Scan = { columns: string[], rows: (number | null)[][], cuts: number[], run: string }

const get = async <T>(url: string) => {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${url}: ${r.status}`)
  return (await r.json()) as T
}

const el = <K extends keyof HTMLElementTagNameMap>(tag: K, style = '', text = '') => {
  const e = document.createElement(tag)
  e.style.cssText = style
  e.textContent = text
  return e
}

export const showBar = async (name: string, run: string) => {
  const tab = await get<Tab>(`/golden/cuts/tab-${name}.json`)
  const scan = await get<Scan>(`/golden/cuts/scan-${run}/pairs.json`)
  const sc = Object.fromEntries(scan.columns.map((c, i) => [c, i]))
  const tc = Object.fromEntries(tab.columns.map((c, i) => [c, i]))
  const from = tab.from, to = tab.to
  const inRange = (n: number) => n > from && n <= to && !tab.refused.some(([a, b]) => n >= a && n <= b + 1)
  const ref = new Set(scan.cuts.filter(inRange))
  const mine = new Set(tab.cuts.filter(inRange))
  const missed = [...ref].filter((n) => !mine.has(n)).sort((a, b) => a - b)
  const extra = [...mine].filter((n) => !ref.has(n)).sort((a, b) => a - b)
  const rowOf = new Map(tab.rows.map((r) => [r[0] as number, r]))
  const both = (n: number) => {
    const r = scan.rows[n - 1]!, t = rowOf.get(n)
    const f = (v: unknown) => (typeof v === 'number' ? v.toFixed(3) : '-')
    return `tells ${f(t?.[tc.tells!])} / ${f(r[sc.tells!])}, unexplained ${f(t?.[tc.unexplained!])} / ${f(r[sc.unexplained!])}, x ${f(t?.[tc.x!])} / ${f(r[sc.x!])}, before ${f(t?.[tc.before!])} / ${f(r[sc.before!])}`
  }

  document.body.innerHTML = ''
  const box = el('div', 'padding: 16px; max-width: 1400px')
  box.append(el('h2', 'margin: 0 0 4px; font-weight: 600', `Cuts of ${tab.file}, frames ${from} to ${to}`))
  box.append(el('div', 'margin-bottom: 12px; color: #aaa',
    `the reference (run ${scan.run.split('/').pop()}): ${ref.size} cuts; the tab, on its own frames: ${mine.size}; ` +
    `found by both ${[...ref].filter((n) => mine.has(n)).length}; missed by the tab ${missed.length}; found by the tab alone ${extra.length}` +
    (tab.refused.length ? `; frames the source refused: ${tab.refused.map(([a, b]) => `${a}-${b}`).join(', ')}` : '')))
  const W = 1360, H = 110, L = 64
  const canvas = el('canvas', `width: ${W}px; height: ${H}px; display: block; background: #1b1b1b`) as HTMLCanvasElement
  canvas.width = W * devicePixelRatio
  canvas.height = H * devicePixelRatio
  const c = canvas.getContext('2d')!
  c.scale(devicePixelRatio, devicePixelRatio)
  const x = (n: number) => L + ((n - from) / (to - from)) * (W - L - 8)
  c.fillStyle = '#333'
  c.fillRect(L, 50, W - L - 8, 10)
  const tick = (n: number, y0: number, y1: number, colour: string, width = 1) => {
    c.strokeStyle = colour
    c.lineWidth = width
    c.beginPath()
    c.moveTo(Math.round(x(n)) + 0.5, y0)
    c.lineTo(Math.round(x(n)) + 0.5, y1)
    c.stroke()
  }
  // the cuts both found first, those of one side only over them, thick, with a mark at the end
  for (const n of ref) if (mine.has(n)) tick(n, 18, 48, '#4a6fa5')
  for (const n of mine) if (ref.has(n)) tick(n, 62, 92, '#4a6fa5')
  const mark = (n: number, y: number, colour: string) => {
    tick(n, Math.min(y, 55), Math.max(y, 55), colour, 3)
    c.fillStyle = colour
    c.beginPath()
    c.arc(x(n), y, 5, 0, 2 * Math.PI)
    c.fill()
  }
  for (const n of missed) mark(n, 10, '#ff5252')
  for (const n of extra) mark(n, 100, '#ffb74d')
  c.fillStyle = '#aaa'
  c.font = '11px system-ui'
  c.fillText('reference', 4, 36)
  c.fillText('tab', 4, 80)
  box.append(canvas)
  const list = el('div', 'margin-top: 12px; font: 12px ui-monospace, monospace; white-space: pre')
  list.textContent = [
    `missed by the tab (red, above): ${missed.length}`, ...missed.map((n) => `  ${n}: ${both(n)}  (tab / reference)`),
    `found by the tab alone (orange, below): ${extra.length}`, ...extra.map((n) => `  ${n}: ${both(n)}  (tab / reference)`),
  ].join('\n')
  box.append(list)
  document.body.append(box)
  return { ref: ref.size, tab: mine.size, missed, extra }
}
