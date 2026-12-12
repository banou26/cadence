import oracleEp from '../tests/golden/oracle-ep-readings.json?raw'
import recordYs from '../tests/golden/record-ys.json?raw'

/** A supplied file takes precedence over these built-in records. */
export const known = [recordYs]
/** The analyst looks up a decision only after finding both ends of the shot. */
export const oracles = [oracleEp]
