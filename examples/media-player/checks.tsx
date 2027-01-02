import type { CadenceAction, CadenceCheck, CadenceChecks } from '@banou/cadence'

const checks: Record<CadenceCheck, string> = {
  edge: 'Gaps at the frame edge',
  blob: 'Invented detail',
  stuck: 'Pixels left behind',
  torn: 'Torn outlines',
  carried: 'Unwanted drawing motion',
  dragged: 'Reversed motion',
}
const reference = import.meta.env.MODE === 'reference'
const keys: CadenceCheck[] = reference ? Object.keys(checks) as CadenceCheck[] : ['blob', 'carried', 'dragged']

const limits = [
  ['frameErrorPercent', 'Frame error (%)', 'Patch test'],
  ['shotErrorPercent', 'Shot error (%)', '1'],
  ['independentPercent', 'Independent motion (%)', 'Auto'],
  ['reversedPercent', 'Reversed motion (%)', '10'],
  ['heldPercent', 'Skipped frames (%)', '50'],
] as const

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

/** Show only the readings the selected worker measures. */
export const Checks = ({ options, change }: { options: CadenceChecks, change: (c: CadenceChecks) => void }) => {
  const action = (key: CadenceCheck) => options[key] ?? 'skip'
  const same = keys.every((key) => action(key) === action('blob'))
  const chooseAll = (next: CadenceAction) => change({ ...options, ...Object.fromEntries(keys.map((k) => [k, next])) })
  const relaxed = keys.some((key) => action(key) === 'keep') || options.frameErrorPercent !== undefined
    || (options.shotErrorPercent ?? 1) > 1 || (options.independentPercent ?? 0) >= 0.5 || (options.reversedPercent ?? 10) > 10
  return (
    <section className="checks" aria-label="Frame checks">
      <div className="all">
        <Action label="All checks" value={same ? action('blob') : undefined} choose={chooseAll} />
        <button type="button" onClick={() => change({})}>Reset to Auto defaults</button>
      </div>
      <div className="individual">
        {keys.map((key) => <Action key={key} label={checks[key]} value={action(key)}
          choose={(next) => change({ ...options, [key]: next })} />)}
      </div>
      <div className="individual thresholds">
        {limits.map(([key, label, placeholder]) => !reference && key === 'reversedPercent' ? null : (
          <label key={key}>{label}
            <input type="number" min="0" max="100" step="any" inputMode="decimal" placeholder={placeholder}
              disabled={(key === 'heldPercent' && options.fallback === false)
                || (key === 'frameErrorPercent' && action('blob') === 'keep')
                || (key === 'reversedPercent' && action('dragged') === 'keep')}
              value={options[key] ?? ''} onChange={({ currentTarget: field }) => {
                if (field.validity.valid) change({ ...options, [key]: field.value === '' ? undefined : field.valueAsNumber })
              }} />
          </label>
        ))}
        {reference && <label>Edge depth
          <select value={options.edgeDepth ?? 16} onChange={(e) => change({ ...options, edgeDepth: Number(e.currentTarget.value) })}>
            {Array.from({ length: 32 }, (_, i) => <option key={i} value={i + 1}>{i + 1} px</option>)}
          </select>
        </label>}
      </div>
      <div className="limits">
        <label><input type="checkbox" checked={options.fallback ?? true}
          onChange={(e) => change({ ...options, fallback: e.currentTarget.checked })} />
          Keep the original shot above the skipped frame limit
        </label>
        {reference && <label><input type="checkbox" checked={options.dragEverywhere ?? true} disabled={action('dragged') !== 'skip'}
          onChange={(e) => change({ ...options, dragEverywhere: e.currentTarget.checked })} />
          Check reversals at every frame change
        </label>}
      </div>
      <p className="caption">Clear a limit to restore its default.</p>
      {relaxed && <p role="status">Relaxed checks can show artifacts or move a drawing that should stay still.</p>}
    </section>
  )
}
