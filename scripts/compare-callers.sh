#!/usr/bin/env bash
# Many callers at once: compare builds of this plugin and a llama-server, on
# one machine, in turns. Works in Git Bash on Windows, too.
#
#   scripts/compare-callers.sh OUT_DIR MODEL.gguf NAME=PROGRAM...
#
# PROGRAM is a build of examples/concurrent_callers.rs, or a llama-server
# (recognised by its file name). Everything is written into OUT_DIR. Rounds
# go on until REPEAT (3) are done or LIMIT (540) seconds have passed, so all
# sides get the same share of whatever else the machine is doing.
#
#   GPU=1             everything on the graphics card
#   CALLERS=8,16,24   PACE=0.2   (pauses as a share of real time)
#   ONE_NODE="old"    names of builds that can't share a model between nodes
#   THREADS=2         CPU threads for every side
#   PORT=8391
set -u
out=$1 model=$2; shift 2
callers=${CALLERS:-8,16,24} port=${PORT:-8391} started=$SECONDS
most=$(tr , '\n' <<<"$callers" | sort -n | tail -1)
mkdir -p "$out"

common=("$model" --callers "$callers" --json "$out/runs.jsonl")
[ -n "${GPU:-}" ] && common+=(--gpu)
[ -n "${THREADS:-}" ] && common+=(--set "backend.threads=$THREADS")

run() { # name program options...
    local name=$1 program=$2; shift 2
    case $program in
    *llama-server*)
        local args=(-m "$model" -np "$most" -c $((4096 * most)) --jinja --host 127.0.0.1 --port "$port")
        [ -n "${GPU:-}" ] && args+=(-ngl 99)
        [ -n "${THREADS:-}" ] && args+=(-t "$THREADS" -tb "$THREADS")
        "$program" "${args[@]}" >"$out/$name.log" 2>&1 &
        local server=$!
        # (The pipe below makes this a process of its own.)
        trap 'kill $server 2>/dev/null' EXIT
        for _ in $(seq 120); do
            curl -s --noproxy '*' "http://127.0.0.1:$port/health" | grep -q '"ok"' && break
            sleep 1
        done
        "$caller" "${common[@]}" --label "$name" --server "127.0.0.1:$port" "$@"
        kill $server; wait $server 2>/dev/null
        trap - EXIT
        ;;
    *)
        case " ${ONE_NODE:-} " in *" $name "*) set -- "$@" --one-node ;; esac
        "$program" "${common[@]}" --label "$name" "$@"
        ;;
    esac 2>>"$out/errors.log" | tail -n +3
}

# Any build of the example can talk to the server: take the last one named,
# or CALLER if there is none.
caller=${CALLER:-}
for side in "$@"; do
    case $side in *llama-server*) ;; *) caller=${side#*=} ;; esac
done

for round in $(seq "${REPEAT:-3}"); do
    for side in "$@"; do
        for mode in "--pace ${PACE:-0.2}" --saturate; do
            [ $((SECONDS - started)) -gt "${LIMIT:-540}" ] && echo "time is up in round $round" && break 3
            run "${side%%=*}" "${side#*=}" $mode
        done
    done
done
echo
"$caller" --summary "$out/runs.jsonl"
