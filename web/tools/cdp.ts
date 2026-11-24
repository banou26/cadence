// A page of the rig's Chrome driven over CDP with nothing enabled but Runtime.evaluate. Playwright tracks every request a
// page makes, and the browser queues each request's body for it: posting the luma of 429 frames grew the browser
// process by 4 GB in 40 s, drained at 50 MB/s after the page was done (2026-11-24). A page that posts gigabytes is
// driven without it, and without playwright connected at all, which would attach to the page and track it anyway.

type Pending = { resolve: (value: Record<string, unknown>) => void, reject: (error: Error) => void }

export const rawPage = async (cdp: string, url: string) => {
  const version = await (await fetch(`${cdp}/json/version`)).json() as { webSocketDebuggerUrl: string }
  const ws = new WebSocket(version.webSocketDebuggerUrl)
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = () => reject(new Error(`no CDP socket at ${cdp}`)) })
  let id = 0
  const pending = new Map<number, Pending>()
  ws.onmessage = (event) => {
    const message = JSON.parse(String(event.data)) as { id?: number, result?: Record<string, unknown>, error?: unknown }
    const waiter = message.id === undefined ? undefined : pending.get(message.id)
    if (!waiter) return
    pending.delete(message.id!)
    if (message.error) waiter.reject(new Error(JSON.stringify(message.error)))
    else waiter.resolve(message.result ?? {})
  }
  const send = (method: string, params: Record<string, unknown> = {}, sessionId?: string) => new Promise<Record<string, unknown>>((resolve, reject) => {
    pending.set(++id, { resolve, reject })
    ws.send(JSON.stringify({ id, method, params, sessionId }))
  })
  const { targetId } = await send('Target.createTarget', { url }) as { targetId: string }
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true }) as { sessionId: string }
  const evaluate = async (expression: string, ms: number) => {
    const timer = new Promise<never>((_, reject) => setTimeout(() => reject(new Error(`${expression.slice(0, 60)}: no answer in ${ms} ms`)), ms))
    const answer = await Promise.race([send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, sessionId), timer]) as
      { result?: { value?: unknown }, exceptionDetails?: { exception?: { description?: string }, text?: string } }
    if (answer.exceptionDetails) throw new Error(answer.exceptionDetails.exception?.description ?? answer.exceptionDetails.text)
    return answer.result?.value
  }
  for (let i = 0; i < 300 && !(await evaluate(`'cadence' in window`, 5000)); i++) await new Promise((resolve) => setTimeout(resolve, 100))
  return {
    /** Calls a harness entry with JSON arguments and returns its JSON answer. */
    call: (name: string, args: unknown[], ms: number) => evaluate(`window.cadence.${name}(...${JSON.stringify(args)})`, ms),
    close: async () => {
      await send('Target.closeTarget', { targetId })
      ws.close()
    },
  }
}
