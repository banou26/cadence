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
consumer and checks the ESM exports and Vite worker URL. The worker must be a separate file
on the page's origin with the same bytes as the build. No upload or registry change occurs.

On success the output contains `package/` and its verified tarball. Use the tarball for
integration testing. Preserve `--tag alpha` on publication so the release does not move `latest`.
