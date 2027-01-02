#!/usr/bin/env bash
# Runs a command beside a real Chrome that no one sees or hears: a nested headless weston on a socket of its own (never
# the owner's niri), the dev server on 127.0.0.1, and the owner's google-chrome-stable wrapper on that socket, muted,
# with a throwaway profile, attached over CDP. The owner's flags only: the Vulkan or ANGLE switches, --enable-features
# and playwright's own launch each removed hardware decode or changed the adapter (measured 2026-09-14).
# Chrome runs as a viewer's does, without --enable-webgpu-developer-features: with it adapter.info carries fields (type,
# driver, backend) a viewer's Chrome never gives, and the engine once relied on one. CADENCE_DEVELOPER=1 adds it, for a
# measurement that wants them beside its numbers (timestamps are then also unquantized).
# The command gets CADENCE_RIG_CDP, CADENCE_RIG_URL, CADENCE_RIG_PID and CADENCE_RIG_SOCKET. Exits non-zero when the
# command failed, a window of the run ever reached niri, Chrome was not muted, a hold file appeared, or anything of the
# run is left at the end ("left behind:" is printed either way).
# usage: CADENCE_OUT=<dir> [CADENCE_HOLD=<file>:<file>] [CADENCE_GOLDEN=<dir>] [CADENCE_DEVELOPER=1] rig/run.sh <command...>
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/node_modules/.bin:$PATH"
: "${CADENCE_OUT:?CADENCE_OUT must name the folder for results, profiles and logs}"
[ $# -ge 1 ] || { echo "usage: rig/run.sh <command...>" >&2; exit 2; }

held() {
  local IFS=:
  for f in ${CADENCE_HOLD:-}; do [ -n "$f" ] && [ -e "$f" ] && { echo "$f"; return 0; }; done
  return 1
}
if h=$(held); then echo "rig: $h exists: no run" >&2; exit 6; fi

name=$(date +%Y%m%d-%H%M%S)-$$
res=$CADENCE_OUT/rig/$name
prof=$CADENCE_OUT/profiles/$name
sock=cadence-web-weston-$$
[ "$sock" != wayland-1 ] || exit 3
mkdir -p "$res" "$prof"
WESTON=${CADENCE_WESTON:-$(command -v weston || echo /nix/store/96yw9qnkghdnn9av8jvz1sl910qpha9m-weston-16.0.0/bin/weston)}
[ -x "$WESTON" ] || { echo "rig: no weston (set CADENCE_WESTON)" >&2; exit 4; }

log() { echo "$(date +%T.%N | cut -c1-12) $*" | tee -a "$res/rig.txt" >&2; }
wpid='' spid='' cpid='' mpid='' xpid='' wloop='' status=0 port=none
developer=()
[ "${CADENCE_DEVELOPER:-}" = 1 ] && developer=(--enable-webgpu-developer-features)

jobs_on_card() {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    a=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null)
    case "$a" in *"$prof"*) ;; *python*|*ffmpeg*|*.exe*) echo -n "[$p ${a:0:70}] " ;; esac
  done
}
state() {
  echo "== $1 $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) hold $(held || echo none) episode $(pgrep -f 'cadence[.]episode' | tr '\n' ' ')game $(pgrep -f 'steamapp[s]/common' | tr '\n' ' ')gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null) amd-busy $(cat /sys/class/drm/card1/device/gpu_busy_percent 2>/dev/null)% jobs: $(jobs_on_card)" >> "$res/state.txt"
}

mine() { pgrep -f -- "--user-data-dir=$prof" | tr '\n' ' '; }
windows() {
  local pids on all
  pids=$(mine)
  all=$(niri msg --json windows 2>/dev/null | jq 'length')
  on=$(niri msg --json windows 2>/dev/null | jq --arg p " $pids" '[.[] | . as $w | select($p | contains(" " + ($w.pid | tostring) + " "))] | length')
  log "window check ($1): $(echo "$pids" | wc -w) chrome processes of this run; their windows on niri: ${on:-?} (of ${all:-?})"
  [ "${on:-1}" = 0 ] || echo "$1 ${on:-?}" >> "$res/windows-seen"
}

# the command's process group: TERM, then KILL some seconds later if any of it is left (a hold file stopped Chrome and
# a tool hung on until it was ended by hand, 2026-11-30)
endCommand() {
  [ -n "$xpid" ] || return 0
  # The shell can receive TERM before setsid has created the group. Stop
  # the child itself in that gap, then check again in case the group raced us.
  if ! kill -TERM -- "-$xpid" 2>/dev/null; then
    if [[ $(ps -o ppid= -p "$xpid" 2>/dev/null) -eq $$ ]]; then
      kill -TERM "$xpid" 2>/dev/null || :
    fi
    kill -TERM -- "-$xpid" 2>/dev/null || return 0
  fi
  for _ in $(seq 50); do pgrep -g "$xpid" >/dev/null || return 0; sleep 0.1; done
  kill -KILL -- "-$xpid" 2>/dev/null
}

cleanup() {
  kill $mpid $wloop 2>/dev/null
  endCommand
  [ -n "$cpid" ] && { windows end; kill -TERM -- "-$cpid" 2>/dev/null; }
  for _ in $(seq 50); do pgrep -f -- "--user-data-dir=$prof" >/dev/null || break; sleep 0.1; done
  pkill -KILL -f -- "--user-data-dir=$prof" 2>/dev/null
  [ -n "$spid" ] && kill -TERM -- "-$spid" 2>/dev/null
  [ -n "$wpid" ] && kill "$wpid" 2>/dev/null
  wait 2>/dev/null
  rm -f "$res/watch"
  rm -f "$XDG_RUNTIME_DIR/$sock" "$XDG_RUNTIME_DIR/$sock.lock"
  rm -rf "$prof"
  state after
  left=$(pgrep -af -- "$prof|$sock|--port $port --strictPort" | grep -v -e pgrep -e 'rig/run.sh')
  [ -n "$xpid" ] && pgrep -g "$xpid" >/dev/null && left="$left command group $xpid: $(pgrep -g "$xpid" | tr '\n' ' ')"
  [ -e "$XDG_RUNTIME_DIR/$sock" ] && left="$left socket"
  log "left behind: ${left:-none}"
  [ -z "$left" ] || status=12
  [ -e "$res/windows-seen" ] && { log "A WINDOW OF THIS RUN REACHED NIRI: $(cat "$res/windows-seen")"; status=10; }
  # a hold the command saw first is a hold all the same
  [ -e "$res/held" ] || { h=$(held) && echo "$h" > "$res/held"; }
  [ -e "$res/held" ] && { log "stopped: $(cat "$res/held") appeared"; status=13; }
  exit "$status"
}
trap cleanup EXIT
trap 'status=130; exit' INT TERM

# Killing a watcher waiting on sleep leaves a child holding inherited
# locks. A timed Bash read on both ends of a private FIFO has no child.
mkfifo -m 600 "$res/watch" || { status=4; exit; }
watchDelay() { read -r -t "$1" <>"$res/watch" || :; }

state before
env -u WAYLAND_DISPLAY -u DISPLAY "$WESTON" --backend=headless --renderer=gl --socket="$sock" --width=1280 --height=800 \
  --idle-time=0 --no-config --log="$res/weston.log" &
wpid=$!
for _ in $(seq 100); do [ -S "$XDG_RUNTIME_DIR/$sock" ] && break; sleep 0.1; done
[ -S "$XDG_RUNTIME_DIR/$sock" ] || { log "weston did not start"; status=4; exit; }
log "weston $wpid on $sock"

port=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
setsid vp dev --host 127.0.0.1 --port "$port" --strictPort > "$res/server.log" 2>&1 &
spid=$!
for _ in $(seq 300); do curl -sf -o /dev/null "http://127.0.0.1:$port/harness/" && break; sleep 0.1; done
curl -sf -o /dev/null "http://127.0.0.1:$port/harness/" || { log "dev server did not start"; status=5; exit; }
log "dev server $spid on 127.0.0.1:$port"

# setsid: Chrome and its children in one process group, ended together. DISPLAY unset and the platform named, so it
# can only reach the nested socket.
setsid env -u DISPLAY WAYLAND_DISPLAY="$sock" NIXOS_OZONE_WL=1 google-chrome-stable --ozone-platform=wayland \
  --user-data-dir="$prof" --mute-audio --no-first-run --no-default-browser-check --disable-sync --password-store=basic \
  "${developer[@]}" --disable-background-timer-throttling --disable-renderer-backgrounding \
  --disable-backgrounding-occluded-windows --remote-debugging-port=0 about:blank > "$res/chrome.log" 2>&1 &
cpid=$!
# The watcher starts AFTER Chrome: a subshell keeps the cpid it was forked with, and one forked before Chrome held an
# empty one, so a hold file never stopped a run (found 2026-11-30: a run went on 12 minutes into a clean run).
# A hold file stops Chrome, then the command's whole group: TERM, and KILL 5 s later (the command's group is known once
# it runs: the watcher reads it from $res/command.pgid).
( while true; do
    state during
    if h=$(held); then
      echo "$h" > "$res/held"
      kill -TERM -- "-$cpid" 2>/dev/null
      xpid=$(cat "$res/command.pgid" 2>/dev/null)
      if [ -n "$xpid" ]; then
        endCommand
        break
      fi
    fi
    watchDelay 1
  done ) &
mpid=$!
for _ in $(seq 200); do [ -s "$prof/DevToolsActivePort" ] && break; sleep 0.1; done
[ -s "$prof/DevToolsActivePort" ] || { log "chrome gave no DevTools port"; status=7; exit; }
cdp=$(head -1 "$prof/DevToolsActivePort")
# A helper can have a lower PID after wraparound. Chrome rewrites its
# command line with spaces, so check both forms of the argument boundary.
browser=$(pgrep -g "$cpid" -f -- "--user-data-dir=$prof" | while read -r p; do
  args=$(tr '\0' ' ' < "/proc/$p/cmdline") || continue
  [[ " $args " == *" --user-data-dir=$prof "* && " $args " != *" --type="* ]] || continue
  echo "$p"
  break
done)
[ -n "$browser" ] || { log "Chrome browser process not found"; status=11; exit; }
log "chrome group $cpid, browser $browser, CDP 127.0.0.1:$cdp, developer features: ${developer[*]:-no}"
tr '\0' ' ' < "/proc/$browser/cmdline" | grep -qE -- '(^| )--mute-audio( |$)' || { log "CHROME IS NOT MUTED"; status=11; exit; }
sleep 0.4
windows early

export CADENCE_RIG_CDP="http://127.0.0.1:$cdp" CADENCE_RIG_URL="http://127.0.0.1:$port" CADENCE_RIG_PID="$browser" \
  CADENCE_RIG_SOCKET="$sock" CADENCE_RIG_RESULTS="$res"
( watchDelay 2.6; windows at-3s; while watchDelay 60; do windows later; done ) &
wloop=$!
# the command in a process group of its own, so that a hold ends all of it (vitest's workers, a tool's children)
# The hold may have come and gone during the early window check.
if [ -e "$res/held" ] || held >/dev/null; then status=13; exit; fi
setsid "$@" &
xpid=$!
echo "$xpid" > "$res/command.pgid"
wait "$xpid"
status=$?
log "command exit $status: $*"
