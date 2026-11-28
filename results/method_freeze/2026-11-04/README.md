# Method freeze, 2026-11-04 (D-56)

The method as it stood on 2026-11-04 is the paper's method. Its record is commit `e2ef176` of the repository in `Paper One/` (the first commit, made 2026-11-07): all 27 files in these checksum lists match it, checked 2026-11-07. Before that commit the lists were the only record; all 16 method files had matched commit `1248728` of a short-lived repository in `src/`, removed on 2026-11-04 when git moved to `Paper One/`.

| File | Holds |
|---|---|
| `method.sha256` | The code that makes the masks: `src/ours/`, `src/motion_gate/`, `src/region_gate.py`, `src/corners.py`, `src/recording.py`, and the settings in `src/settings/` |
| `bench.sha256` | The code that runs and scores SLAM: the runner, the scorers, `masked_bag.py`, `session.sh`, the Dockerfiles and `docker-compose.yml` |

Check before the final table (M1, M1b), from `Paper One/`:

```bash
sha256sum -c results/method_freeze/2026-11-04/method.sha256 results/method_freeze/2026-11-04/bench.sha256
```

Every line must say `OK`. A change to a method file after this date reopens the freeze, and needs a decision. A change to a bench file is logged with the session it affects.

Open failures that stay open and are reported as limits: F-20 (part 1b), F-25, F-26.
