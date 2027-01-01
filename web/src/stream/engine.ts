// The fast worker is built separately. A player cannot switch engines in a running scan.
export const fastScan = import.meta.env?.MODE === 'fast'
