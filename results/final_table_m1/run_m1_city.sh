#!/usr/bin/env bash
# M1 (F6-T3), second sitting 2026-11-08: the three city flights left on 2026-11-07.
# Same as run_m1.sh, list cut to city day low, mid, high. ORB-SLAM3 alone, then ours (5-picture test, own motion),
# per recording, 10 runs each, one session. Method as frozen (D-56).
set -u
cd "/home/abdullah/Work/Research Paper/Paper One"
LOG=$1
RECORDINGS=(
    viode_city_day_low viode_city_day_mid viode_city_day_high
)
step() {
    echo "=== $(date '+%F %T') START $*" >>"$LOG"
    scripts/session.sh run "$@" >>"$LOG" 2>&1
    echo "=== $(date '+%F %T') END exit=$? $*" >>"$LOG"
}
echo "=== $(date '+%F %T') M1 second sitting begins (city low, mid, high)" >>"$LOG"
for recording in "${RECORDINGS[@]}"; do
    step baseline_viode.py --only "$recording" --runs 10
    step region_gate.py --only "$recording" --test window --motion own --runs 10
done
echo "=== $(date '+%F %T') M1 second sitting ends" >>"$LOG"
