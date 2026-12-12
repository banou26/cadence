import type { Edition } from '../src/play/choose.ts'

/** Reference runs 1908 through 1914. Only the first uses the analyst to find the cuts during play. */
export const library: readonly Edition[] = [
  {
    size: 2874613537, sample: '0a48100d0cdab0c6aa94b504f2313598d4dc4daf6410094a7657dc247c16638e',
    load: () => import('../tests/golden/oracle-ep-readings.json?raw'), oracle: true,
  },
  {
    size: 852810171, sample: '3a51fb9b748cec8e0feb50163fc6bd9fb501b63fc91146505d180b62e63ca87d',
    load: () => import('../tests/golden/record-lh-readings.json?raw'),
  },
  {
    size: 1447114629, sample: '443d1a6e4091ec102fe9ac8b7957ee3e47c286bc1e80f25009f1c191b762dab9',
    load: () => import('../tests/golden/record-ys-readings.json?raw'),
  },
  {
    size: 1450474054, sample: '6378d5b2ceffd99655626c36992efef35afefc581bbd01f610e74ef4114dc189',
    load: () => import('../tests/golden/record-rz-readings.json?raw'),
  },
  {
    size: 916733155, sample: 'e7891ea49a20584efaa091e59d0111427797903765d49cfb632513f9d09179bc',
    load: () => import('../tests/golden/record-yn-readings.json?raw'),
  },
  {
    size: 1462192309, sample: '1586d6ec6b2ec3987d3fec464ef0ef9cdb8888f4cdcc55c59e2f66a8a79cbf0a',
    load: () => import('../tests/golden/record-wi-readings.json?raw'),
  },
  {
    size: 1452699411, sample: 'd4157af15a5c6bb49b8a20e983ac1e973a55cc6eb52746a82eeb6a1df96d6ec3',
    load: () => import('../tests/golden/record-tg-readings.json?raw'),
  },
]
