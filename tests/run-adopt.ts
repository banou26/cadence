import { copyFile, readdir, rename, rmdir, unlink } from 'node:fs/promises'
import { nextRunFolder } from './run-folder.ts'

// Usage: node --import tsx tests/run-adopt.ts <finished output directory> <label> ['<run details json>']
// Moves a run written elsewhere (OUT=...) into the next numbered run folder, run.json recording where it came from.
const [from, label, detailsJson = '{}'] = process.argv.slice(2)
const folder = await nextRunFolder(label, { movedFrom: from, ...JSON.parse(detailsJson) })
// A scratch folder can sit on another filesystem, where rename refuses: copy, then remove.
const move = async (source: string, target: string) => { try { await rename(source, target) } catch { await copyFile(source, target); await unlink(source) } }
for (const name of await readdir(from)) if (name !== 'run.json') await move(`${from}/${name}`, `${folder}/${name}`)
await rmdir(from).catch(() => undefined)
console.log(folder)
