// Keep the reference engine for its golden tests and its standalone build.
export const fastScan = import.meta.env?.MODE === 'production' || import.meta.env?.MODE === 'fast'
