import { readFile, readdir, writeFile } from 'node:fs/promises'
// Usage: node --import tsx tests/reference/page.ts <reference directory> <notes.json>
// The page the owner validates the reference on: <reference>/index.html, local, beside the images it shows. The
// layers and their drawings (notes.json: { title, intro, layers: [{ name, what, drawings }], doubts: [{ frame,
// where, what }], scores: [{ run, line }] }), then per layer its strip across the key frames
// (sheets/strip-<layer>.png, tests/reference/strips.ts), the plate, and per key frame its sheet (sheets/f<frame>.png,
// tests/reference/sheet.ts), each image opening at full size.
const [reference, notesFile] = process.argv.slice(2)
type Notes = { title: string; intro: string[]; layers: { name: string; what: string; drawings: string }[]; doubts: { frame: number; where: string; what: string }[]; scores: { run: string; line: string }[]; plate?: string }
const notes = JSON.parse(await readFile(notesFile, 'utf8')) as Notes
const sheets = (await readdir(`${reference}/sheets`)).sort((a, b) => a.localeCompare(b, undefined, { numeric: true }))
const escape = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
const figure = (src: string, caption: string) => `<figure><a href="${src}"><img src="${src}" loading="lazy" alt="${escape(caption)}"></a><figcaption>${escape(caption)}</figcaption></figure>`
const strips = notes.layers.map(l => sheets.includes(`strip-${l.name}.png`) ? figure(`sheets/strip-${l.name}.png`, `${l.name} on each key frame`) : '').join('\n')
const frames = sheets.filter(s => /^f\d+\.png$/.test(s)).map(s => figure(`sheets/${s}`, `frame ${s.slice(1, -4)}: source, labels, each layer, scenery (magenta where the plate does not know it)`)).join('\n')
const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escape(notes.title)}</title>
<style>
:root { --bg: #fafaf8; --fg: #1d1d1b; --muted: #6b6b66; --line: #deded8; --card: #ffffff; }
@media (prefers-color-scheme: dark) { :root { --bg: #161615; --fg: #ececea; --muted: #a2a29c; --line: #34342f; --card: #1f1f1d; } }
body { margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.5 system-ui, sans-serif; }
main { max-width: 1400px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 26px; margin: 0 0 8px; } h2 { font-size: 19px; margin: 36px 0 10px; border-bottom: 1px solid var(--line); padding-bottom: 4px; }
p { max-width: 80ch; } .muted { color: var(--muted); }
table { border-collapse: collapse; width: 100%; background: var(--card); } th, td { text-align: left; vertical-align: top; padding: 6px 10px; border-bottom: 1px solid var(--line); }
figure { margin: 12px 0; } img { max-width: 100%; height: auto; border: 1px solid var(--line); background: #000; }
figcaption { color: var(--muted); font-size: 13px; } code { font-size: 13px; }
</style></head><body><main>
<h1>${escape(notes.title)}</h1>
${notes.intro.map(p => `<p>${escape(p)}</p>`).join('\n')}
<h2>Layers</h2>
<table><thead><tr><th>layer</th><th>what it is</th><th>new drawings</th></tr></thead><tbody>
${notes.layers.map(l => `<tr><td>${escape(l.name)}</td><td>${escape(l.what)}</td><td>${escape(l.drawings)}</td></tr>`).join('\n')}
</tbody></table>
<h2>Each layer across the key frames</h2>
${strips}
${notes.plate ? `<h2>The plate</h2>\n${figure(notes.plate, 'the reference plate: every world point from the frames where nothing stands over it, magenta where no frame shows it')}` : ''}
<h2>Key frames</h2>
${frames}
${notes.scores.length ? `<h2>The pipeline against it</h2><table><tbody>${notes.scores.map(s => `<tr><td>${escape(s.run)}</td><td>${escape(s.line)}</td></tr>`).join('')}</tbody></table>` : ''}
${notes.doubts.length ? `<h2>Where the labels are least sure</h2><table><thead><tr><th>frame</th><th>where (world)</th><th>what</th></tr></thead><tbody>${notes.doubts.map(d => `<tr><td>${d.frame}</td><td><code>${escape(d.where)}</code></td><td>${escape(d.what)}</td></tr>`).join('')}</tbody></table>` : ''}
</main></body></html>
`
await writeFile(`${reference}/index.html`, html)
console.log(`${reference}/index.html: ${notes.layers.length} layers, ${sheets.filter(s => /^f\d+\.png$/.test(s)).length} key frames`)
