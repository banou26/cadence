# Preparing an npm alpha

Run from `web/` with the project's locked dependencies installed. The checkout and the
archive produced by `npm run pack:lib` stay private. Set `output` to a new directory
under the current run to keep the registry candidate separate from local player kits.

```sh
cap="$HOME/dev/agent/rigs/capped-run/capped.sh"
"$cap" -m 12 cadence-alpha npm run stage:alpha -- "$output"
```

Omit `-- "$output"` to check the archive and discard it. The command builds the library,
copies the distribution and README, removes `private` only from the copy and sets
public access and the `alpha` tag.
It accepts versions ending in `-alpha.N`. The license remains `UNLICENSED`.

The script packs the copy, checks its file list, and runs an offline `npm publish --dry-run`
with an explicit `--tag alpha`. It also installs that tarball into an empty TypeScript
consumer and checks the ESM exports and Vite worker URLs. In alpha.36,
`worker.js` and the compatibility import `fast-worker.js` must resolve to the
same Fast asset. The previous worker ships separately as `reference-worker.js`.
Both assets must load from the page's origin with the same bytes as the build.
No upload or registry change occurs.

On success the output contains `package/` and its verified tarball. Use that tarball
for local integration tests.

## Publish from GitHub

Run [Publish Cadence](../../.github/workflows/publish-lib.yml) on `main` with the
exact version in `web/library/package.json`. The check job builds and tests the
archive. The publish job verifies its integrity, uses npm trusted publishing with
`--tag alpha` and downloads the published archive to verify it again. The registry
can list a new version before its tarball is available.

The workflow also advances `latest` if it points to an older alpha of the same
series. A stable default stays in place. To resume an interrupted publication,
first check the registry and the original workflow artifact. A retry can reuse
an existing version only when the archive matches byte for byte.
