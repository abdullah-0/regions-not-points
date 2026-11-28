#!/usr/bin/env bash
# M1b and the vehicle column (D-62), 2026-11-08. First the mask scores with no SLAM (region_score.py, our own motion,
# all nine recordings), then one sitting on the four crowded flights, 10 runs per column, per flight in this order:
# ORB-SLAM3 alone, every vehicle hidden by the labels, Dynam-SLAM's test, ours with the true motion, the true labels.
# The scorer runs first, not beside SLAM, since CPU load is the main suspect for F-19. Method as frozen (D-56).
set -u
cd "/home/abdullah/Work/Research Paper/Paper One"
LOG=$1
RECORDINGS=(viode_parking_lot_mid viode_parking_lot_high viode_city_day_mid viode_city_day_high)
step() {
    echo "=== $(date '+%F %T') START $*" >>"$LOG"
    scripts/session.sh run "$@" >>"$LOG" 2>&1
    echo "=== $(date '+%F %T') END exit=$? $*" >>"$LOG"
}
echo "=== $(date '+%F %T') M1b begins" >>"$LOG"
sha256sum -c results/method_freeze/2026-11-04/method.sha256 results/method_freeze/2026-11-04/bench.sha256 >>"$LOG" 2>&1 \
    || { echo "=== $(date '+%F %T') freeze check FAILED, stopping" >>"$LOG"; exit 1; }
step region_score.py --motion own
for recording in "${RECORDINGS[@]}"; do
    step baseline_viode.py --only "$recording" --runs 10
    step vehicle_gate.py --only "$recording" --runs 10
    step point_gate.py --only "$recording" --runs 10
    step region_gate.py --only "$recording" --test window --motion true --runs 10
    step oracle_gate.py --only "$recording" --runs 10
done
echo "=== $(date '+%F %T') M1b ends" >>"$LOG"
