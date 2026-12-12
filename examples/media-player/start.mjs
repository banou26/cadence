import { createServer } from 'node:http'
import { createReadStream } from 'node:fs'
import { readdir, stat } from 'node:fs/promises'
import { extname } from 'node:path'

const root = new URL('./dist/', import.meta.url)
const types = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.wasm': 'application/wasm',
  '.woff2': 'font/woff2',
  '.otf': 'font/otf',
}
const files = new Map()
for (const folder of ['', 'assets/']) {
  for (const file of await readdir(new URL(folder, root), { withFileTypes: true })) {
    const type = types[extname(file.name)]
    if (!file.isFile() || !type) continue
    const path = new URL(folder + file.name, root)
    const { size } = await stat(path)
    files.set('/' + folder + file.name, { path, type, size })
  }
}

const server = createServer((request, response) => {
  const name = request.url.split('?')[0]
  const file = files.get(name === '/' ? '/index.html' : name)
  if (!file || !['GET', 'HEAD'].includes(request.method)) {
    response.writeHead(404).end()
    return
  }
  response.writeHead(200, { 'Content-Type': file.type, 'Content-Length': file.size })
  if (request.method === 'HEAD') response.end()
  else createReadStream(file.path).on('error', () => response.destroy()).pipe(response)
})

server.listen(Number(process.argv[2] ?? 4173), '127.0.0.1', () => {
  console.log('Open http://127.0.0.1:' + server.address().port + '/ in your browser. Press Ctrl+C to stop.')
})
