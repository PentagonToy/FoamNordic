#!/usr/bin/env bash

set -Eeuo pipefail

repository=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
echo_worker=${FOAMNORDIC_ECHO:?Set FOAMNORDIC_ECHO to the foamnordic_openfoam_echo executable}
export FOAMNORDIC_SDK=${FOAMNORDIC_SDK:-$(foamnordic dir --runtime)}
ranks=${FOAMNORDIC_MPI_RANKS:-1}
[[ "$ranks" = 1 || "$ranks" = 2 ]] || { echo "Use one or two MPI ranks." >&2; exit 1; }

work=$(mktemp -d "${FOAMNORDIC_TEST_ROOT:-${TMPDIR:-/tmp}}/solver-hook.XXXXXX")
echo "Solver hook test files: $work"
pids=()
cleanup()
{
    for pid in ${pids[@]+"${pids[@]}"}; do
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT

cp -R "$repository/tools/openfoam/solverHookProbe" "$work/probe"
export FOAM_USER_APPBIN="$work/bin"
mkdir -p "$FOAM_USER_APPBIN"
(cd "$work/probe" && wmake) >"$work/build.log" 2>&1 ||
    { tail -50 "$work/build.log"; exit 1; }

cp -R "$repository/tutorials/openfoam_tutorials/incompressible/laminar/lidDrivenCavity" "$work/case"
cd "$work/case"
blockMesh >"$work/blockMesh.log" 2>&1

cat > system/solverHooks <<'DICT'
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      solverHooks;
}
reaction
{
    address "unix://reaction-{rank}.sock";
    sharedMemory false;
    inputs (temperature);
    outputs (reactionRate);
}
boundary
{
    address "unix://boundary-{rank}.sock";
    sharedMemory false;
    inputs (temperature);
    outputs (reactionRate);
    observation
    {
        path "boundary-observation-{rank}.jsonl";
        fields (reactionRate);
        reductions { reactionRate (max); }
    }
}
state
{
    address "unix://state-{rank}.sock";
    sharedMemory false;
    inputs (progress wallSample);
    inputExpressions ("add(localTemperature, temperature)" "temperature");
    inputPatches (none movingWall);
    outputs (unregisteredFraction unregisteredSupport);
    outputKeys (fraction support);
    outputPatches (none movingWall);
    observation
    {
        path "state-observation-{rank}.jsonl";
        fields (massFraction);
        reductions { massFraction (mean); }
    }
}
DICT

if (( ranks == 2 )); then
    foamDictionary system/decomposeParDict -entry numberOfSubdomains -set 2 >/dev/null
    foamDictionary system/decomposeParDict -entry hierarchicalCoeffs/n -set '(2 1 1)' >/dev/null
    decomposePar >"$work/decomposePar.log" 2>&1
fi

wait_socket()
{
    local socket=$1
    local pid=$2
    local i
    for ((i = 0; i < 100; ++i)); do
        [[ ! -S "$socket" ]] || return 0
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.1
    done
    echo "Worker did not open $socket" >&2
    exit 1
}

for ((rank = 0; rank < ranks; ++rank)); do
    "$echo_worker" "unix://reaction-$rank.sock" reactionRate 3 --source temperature \
        >"$work/reaction-$rank.log" 2>&1 &
    pids+=("$!")
    wait_socket "reaction-$rank.sock" "$!"
    "$echo_worker" "unix://boundary-$rank.sock" reactionRate 3 --source temperature \
        >"$work/boundary-$rank.log" 2>&1 &
    pids+=("$!")
    wait_socket "boundary-$rank.sock" "$!"
    "$echo_worker" "unix://state-$rank.sock" fraction --source progress --copy support wallSample \
        >"$work/state-$rank.log" 2>&1 &
    pids+=("$!")
    wait_socket "state-$rank.sock" "$!"
done

probe="$FOAM_USER_APPBIN/foamnordicOpenFOAMSolverHookProbe"
if (( ranks == 2 )); then
    "${FOAMNORDIC_TEST_MPIRUN:-mpirun}" -np 2 "$probe" -parallel >"$work/probe.log" 2>&1 &
else
    "$probe" >"$work/probe.log" 2>&1 &
fi
probe_pid=$!
pids+=("$probe_pid")
for ((i = 0; i < 300; ++i)); do
    kill -0 "$probe_pid" 2>/dev/null || break
    sleep 0.1
done
if kill -0 "$probe_pid" 2>/dev/null || ! wait "$probe_pid"; then
    tail -60 "$work/probe.log"
    exit 1
fi
grep "Named solver hooks and staged output: PASS" "$work/probe.log"
python3 - "$ranks" <<'PY'
import json
import sys
from pathlib import Path

for rank in range(int(sys.argv[1])):
    lines = Path(f"state-observation-{rank}.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    assert [record["exchange_index"] for record in records] == [0, 3], records
    assert [record["topology_generation"] for record in records] == [0, 1], records
    for record, mean in zip(records, (0.5, 0.75), strict=True):
        summary = record["summary"]["massFraction"]
        assert summary == {"mean": mean, "count": summary["count"]}, record
        assert summary["count"] > 0, record
    lines = Path(f"boundary-observation-{rank}.jsonl").read_text().splitlines()
    [record] = [json.loads(line) for line in lines]
    assert record["exchange_index"] == 1, record
    assert record["summary"]["reactionRate"]["maximum"] == 12, record
PY
