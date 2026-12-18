/** A display read whose frames the source refused (src/source/index.ts `Got`, verdict 'refused'): the pictures
 * of that shot could not be verified. Only that shot stays original. Every other error ends the run. */
export class UnverifiedPictures extends Error {}
