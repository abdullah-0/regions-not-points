"""D-44: does the port in src/ give the probe's numbers? Runs own_motion_pairs.py on src as it now is.

With FALLBACK_REACH_PX set to the reach of the probe's whole-drive run (30 px) it compares every pair with
reach_hybrid_own/pairs_to_120s.csv; with the port's own 50 px it only writes the table.
Run in the container: PYTHONPATH=~/src:. python3 verify_port.py <reach px>
"""

import csv
import statistics
import sys

import motion_gate.point_test as point_test
import own_motion_pairs

COLUMNS = ("own_step_m", "step_error_cm", "own_speed_m_s", "refreshed", "flagged", "tested")


def main():
    reach_px = float(sys.argv[1])
    point_test.FALLBACK_REACH_PX = reach_px
    out_folder = f"port_reach{reach_px:.0f}"
    sys.argv = ["own_motion_pairs.py", "120", out_folder]
    own_motion_pairs.main()
    port = list(csv.DictReader(open(f"{out_folder}/pairs_to_120s.csv")))
    errors = sorted(float(row["step_error_cm"]) for row in port)
    print(f"port, reach {reach_px:.0f} px: {len(port)} pairs, step error median {statistics.median(errors):.1f} cm, worst 5% {errors[int(0.95 * len(errors))]:.1f} cm")
    if reach_px == 30:
        probe = list(csv.DictReader(open("reach_hybrid_own/pairs_to_120s.csv")))
        differing = {column: sum(a[column] != b[column] for a, b in zip(port, probe)) for column in COLUMNS}
        print(f"against the probe: {len(port)} and {len(probe)} pairs; pairs differing per column: {differing}")


if __name__ == "__main__":
    main()
