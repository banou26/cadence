#!/usr/bin/env bash
# Project python. NixOS has no global /usr/lib, so the loader search path for pip wheels
# is resolved once from shell.nix and cached in .env-libs.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -s "$ROOT/.env-libs" ]; then
  nix-shell "$ROOT/shell.nix" --run 'printf %s "$LD_LIBRARY_PATH"' > "$ROOT/.env-libs"
fi
export LD_LIBRARY_PATH="$(cat "$ROOT/.env-libs")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$ROOT/.venv/bin/python" "$@"
