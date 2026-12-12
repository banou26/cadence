import type { CadenceAction, CadenceCheck, CadenceChecks } from '@banou/cadence'

const checks: Record<CadenceCheck, string> = {
  edge: 'Gaps at the frame edge',
  blob: 'Invented detail',
  stuck: 'Pixels left behind',
  torn: 'Torn outlines',
  carried: 'Unwanted drawing motion',
  dragged: 'Reversed motion',
}
const keys = Object.keys(checks) as CadenceCheck[]

const Action = ({ label, value, choose }: { label: string, value?: CadenceAction, choose: (a: CadenceAction) => void }) => (
  <label>{label}
    <select value={value ?? ''} onChange={(e) => choose(e.currentTarget.value as CadenceAction)}>
      {value === undefined && <option value="" disabled>Mixed</option>}
      <option value="skip">Original frame</option>
      <option value="shot">Original shot</option>
      <option value="keep">Keep interpolation</option>
    </select>
  </label>
)

export const Checks = ({ options, change }: { options: CadenceChecks, change: (c: CadenceChecks) => void }) => {
  const action = (key: CadenceCheck) => options[key] ?? 'skip'
  const same = keys.every((key) => action(key) === action('edge'))
  const chooseAll = (next: CadenceAction) => change({ ...options, ...Object.fromEntries(keys.map((k) => [k, next])) })
  return (
    <section className="checks" aria-label="Frame checks">
      <div className="all">
        <Action label="All checks" value={same ? action('edge') : undefined} choose={chooseAll} />
        <button type="button" onClick={() => change({})}>Reset to Auto defaults</button>
      </div>
      <div className="individual">
        {keys.map((key) => <Action key={key} label={checks[key]} value={action(key)}
          choose={(next) => change({ ...options, [key]: next })} />)}
      </div>
      <div className="limits">
        <label>Edge depth
          <select value={options.edgeDepth ?? 8} onChange={(e) => change({ ...options, edgeDepth: Number(e.currentTarget.value) })}>
            {Array.from({ length: 32 }, (_, i) => <option key={i} value={i + 1}>{i + 1} px</option>)}
          </select>
        </label>
        <label><input type="checkbox" checked={options.fallback ?? true}
          onChange={(e) => change({ ...options, fallback: e.currentTarget.checked })} />
          Keep the whole shot original if over half the in-between frames fail.
        </label>
      </div>
      {keys.some((key) => action(key) === 'keep') &&
        <p role="status">Keeping interpolation can show visible artifacts where a check fails.</p>}
    </section>
  )
}
