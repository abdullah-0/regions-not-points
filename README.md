# UAV Research Workspace

GNSS-denied navigation research. The simulation stack runs in Docker so the host OS stays untouched and the setup is reproducible.

## Stack

| Component | Version |
|---|---|
| Container base | `osrf/ros:jazzy-desktop-full` (Ubuntu 24.04), pinned by digest `sha256:ae7ad3ac…` in the `Dockerfile` |
| ROS 2 | Jazzy |
| Gazebo | Harmonic |
| PX4 Autopilot (SITL) | `v1.16.2` |
| px4_msgs | commit `392e831` on `release/1.16` (must match PX4) |
| px4_ros_com | commit `86e9aeb` |
| Micro XRCE-DDS Agent | `v2.4.3` |
| MAVSDK-Python | `3.17.4` (pinned exactly. Must stay below v4, which replaced the gRPC API our code uses) |
| ORB-SLAM3 | commit `4452a3c` (a learning tool, not the chosen baseline. See D-13) |
| Pangolin | `v0.9.6` (viewer library for ORB-SLAM3) |
| evo | `1.37.1` (scores an estimated path against the true path. See D-14) |
| rosbags | `0.11.6` (reads VIODE's ROS 1 bags without ROS 1) |
| LaTeX, for the paper | TeX Live 2023 from Ubuntu 24.04, in its own image `uav-paper:texlive2023` from `paper.Dockerfile`, base pinned by digest `sha256:68ee2200…` (D-41) |

## Host requirements

NVIDIA driver, Docker with Compose, and the NVIDIA Container Toolkit.

## Layout

```
Dockerfile           image definition
docker-compose.yml   container: host network, GPU, X11; and the paper's LaTeX service, run per build
paper.Dockerfile     the paper's own image: LaTeX only (D-41)
paper/               the paper's LaTeX source, for Robotics and Autonomous Systems (D-40). The PDF goes to paper/build/ (git-ignored)
scripts/             host commands: build.sh (first-time setup), session.sh (run a session)
src/                 Python code, mounted at ~/src in the container
ws/                  ROS 2 workspace, mounted at ~/uav_ws in the container
gz_cache/            Gazebo Fuel model cache, mounted at ~/gz_cache (git-ignored)
flight_logs/         PX4 flight logs (.ulg), one per flight, by date (git-ignored)
datasets/            public recordings such as EuRoC and VIODE, mounted read-only at ~/datasets (git-ignored)
results/             experiment output, mounted at ~/results. Summaries and probe scripts are tracked; raw runs, bags, pictures and probe data/ are git-ignored
pages/               page builders and the pages they write, mounted at ~/pages. The built pages are git-ignored
literature/          papers (PDFs, git-ignored) and the notes file papers.toml, mounted read-only at ~/literature
failures/            the failure log of our gate: failures.toml and one picture per failure (D-26). Not mounted in the container
notebooks/           Jupyter notebooks that step through our method one picture at a time, mounted at ~/notebooks (D-28)
```

Inside `src/`:

```
vehicle.py, test_flight.py     the simulator flight
recording.py                   one recording on disk, in the EuRoC folder layout
viode.py                       converts a VIODE bag into that layout, and pulls out its label pictures
kitti.py                       converts a KITTI raw drive into that layout, with the 100 Hz IMU and the true path (odometry poses, or the GPS/IMU)
orb_slam3.py                   runs ORB-SLAM3 on a recording with no windows
scoring.py                     error against the true path, with evo (rules in D-15), and KITTI's drift as in its devkit
experiment.py                  what experiments share: the VIODE flights, the run loop, the tables, the session folder
corners.py                     corner points from OpenCV's ORB with ORB-SLAM3's settings, and how many fall on a mask
baseline_viode.py              experiment: ORB-SLAM3 as it is
baseline_kitti.py              experiment: ORB-SLAM3 as it is on KITTI drive 01, two cameras only (D-36)
drift_kitti.py                 KITTI's drift for the saved runs of a baseline_kitti session, no new run
moving_share.py                experiment: how much of each frame is moving car
hiding_trial.py                experiment: four ways to hide a moving car, tried on one flight
oracle_gate.py                 experiment: ORB-SLAM3 with the moving cars hidden by the true labels
point_test_score.py            experiment: Dynam-SLAM's test for moving points, scored against the true labels
point_gate.py                  experiment: ORB-SLAM3 with the points Dynam-SLAM's test flags hidden, with the true camera motion (a best case)
region_score.py                experiment: our region gate beside their gate and the labels, scored on chosen pictures, no SLAM
region_sheet.py                the check sheet: every stage of the region gate on the real pictures, in order
region_gate.py                 experiment: ORB-SLAM3 with our region gate's area hidden in both pictures, with the true camera motion (a best case) or, with --motion own, its own
motion_gate/                   the parts every gate uses, and Dynam-SLAM's test, a plain Python package (D-20, D-22)
    labels.py                  reads VIODE's true labels and gives the mask of moving cars for a picture
    gating.py                  hides masked pixels and writes the result as a new recording; moves an area to the right picture by disparity
    stereo.py                  the camera pair from a settings file: straightened pictures and the depth picture
    camera_motion.py           how the camera moved between two pictures: from the true path, or from the IMU with refreshes from the stereo points
    point_test.py              Dynam-SLAM's test: each point's 3D motion, its uncertainty, and the flag; the loop over picture pairs; masks from the flagged points
ours/                          only what the paper claims as new, a plain Python package (D-22)
    regions.py                 Part 1: depth pieces, the vote of the 7 nearest corners, and the area to hide
    window_test.py             their 3D test across 5 pictures, with each corner followed step by step
    layers.py                  the floor and ceiling (D-31): found once with gravity, carried with the camera motion, and the corners on them that can be trusted
    own_motion.py              our own camera motion: the IMU, refreshed from trusted floor and ceiling corners when they give a fit, else from every corner called still
settings/                      ORB-SLAM3 settings files for datasets it does not ship one for
```

Inside `pages/`:

```
status_page.py                 builds status.html from the results tables and goals.toml
goals.toml                     the target, milestones, open problems, and next steps shown on the status page
literature_page.py             builds literature.html from literature/papers.toml
page.py                        what both builders share: the page shell and the link bar
page.css                       the styles of both pages, inlined into each page
```

## Changes from upstream PX4

PX4's GStreamer video-stream plugin (`GstCameraSystem`) is removed from its Gazebo server config at image build. With camera models it queues every frame without dropping any, so Gazebo's RAM grows about 110 MB/s until the host freezes ([PX4 #27296](https://github.com/PX4/PX4-Autopilot/issues/27296)). Camera images still publish on Gazebo topics. Only the H.264 stream to QGroundControl on UDP 5600 is lost.

PX4's simulator default for logging is changed from `SDLOG_MODE 1` (boot until first disarm) to `0` (arm until disarm) at image build. With the upstream default, an idle simulator writes about 1 GB of log per hour.

The container is capped at 8 GB of RAM with no swap, so a runaway process is killed inside the container instead of freezing the host.

## Changes from upstream ORB-SLAM3

Three changes are made at image build. Without them it does not build or run on Ubuntu 24.04.

- It is compiled as C++14, not C++11. Pangolin's headers do not compile as C++11.
- Its helper libraries DBoW2 and g2o are compiled as C++14 too. Left at the compiler default (C++17), the first run aborts with `double free or corruption` right after the first map is created.
- The stereo-inertial EuRoC example opens the viewer. Upstream runs that example with no viewer.

Only the four EuRoC examples are built. The code is compiled with `-march=native`, so the binaries are tied to the CPU that built the image.

## First-time setup

```bash
scripts/build.sh
```

It builds the image, starts the container, clones `px4_msgs` and `px4_ros_com` into `ws/src/` at their pinned commits, builds the ROS 2 workspace, and confirms ROS 2 sees both packages. The first image build takes 20 to 40 minutes. The script is safe to run again: finished steps are fast.

Extra arguments go to `docker compose build`. For example, to compile with fewer parallel jobs:

```bash
scripts/build.sh --build-arg BUILD_JOBS=4
```

## Running a session

```bash
scripts/session.sh start                 # container, agent, and simulator. Waits until ready.
scripts/session.sh run test_flight.py    # takes off to 5 m, hovers 10 s, lands
scripts/session.sh stop
```

`start` returns once PX4 is connected to the agent and `/fmu` topics flow in ROS 2. It then prints the status.

| Command | Does |
|---|---|
| `start [--headless] [--world NAME]` | Starts the container, the XRCE agent, and the simulator. Runs `xhost +local:` so the Gazebo window can open. |
| `stop` | Stops the simulator and the agent. The container stays up. |
| `down` | `stop`, then removes the container. |
| `status` | Shows the container, simulator, agent, notebook, `/fmu` topic count, and arm state. |
| `logs sim`, `logs agent`, or `logs notebook` | Follows a log. Leave with Ctrl+C. |
| `attach sim`, `attach agent`, or `attach notebook` | Opens the tmux session. `attach sim` is the `pxh>` console. Leave with Ctrl+b, then d. |
| `run FILE [ARGS]` | Runs a file from `src/` in the container with the ROS 2 environment loaded. |
| `page status` or `page literature` | Builds that page in `pages/`. |
| `notebook` | Starts JupyterLab in the container on `127.0.0.1:8890` and prints the address of `notebooks/step_by_step.ipynb`, with its login token. Run it again to see the address. `notebook stop` stops it. |
| `paper` | Builds `paper/main.tex` into `paper/build/main.pdf` in a fresh container of the paper's image. Needs neither the bench container nor the simulator. |

For a plain shell in the container: `docker exec -it uav bash`.

### Good to know

- **Simulator without the window:** `scripts/session.sh start --headless`. It uses less memory, and the camera still works.
- **Another world:** `scripts/session.sh start --world baylands`. An unknown name lists the worlds that exist. The default is PX4's `default` world.
- **Changing the world or headless mode:** stop, then start again.
- **Repeat flights:** rerun `test_flight.py` as often as you like without restarting the simulator.
- **Rebuilding:** run `scripts/build.sh` after editing the `Dockerfile` or adding a ROS 2 package. Only the changed steps are redone.
- **Flight logs:** each flight writes one `.ulg` file to `flight_logs/<date>/`, named by its UTC start time. Nothing is logged while the drone sits disarmed. The files survive `session.sh down`.
- **Where to save work:** files in `src/`, `ws/`, and `notebooks/` on the host appear inside the container. Anything saved elsewhere in the container is lost on `session.sh down`.
- **Stepping through our method:** `scripts/session.sh notebook`, then open the printed address in a browser. Each cell of `step_by_step.ipynb` runs one step on one picture with the code in `src/` and shows the real picture. Edit a file in `src/ours/`, run the cell again, and the change is picked up. Run All Cells takes under a minute. Clear the outputs before saving if the notebook is to be committed.
- **If the desktop gets slow:** `scripts/session.sh status` shows the container's memory. Gazebo with the camera drone normally sits under about 1.5 GB. If it climbs toward the 8 GB cap, something is wrong.

## Running ORB-SLAM3 on a recording

A recording is a public dataset: what the cameras and the IMU saw during one flight, plus the true path. The first one is EuRoC `MH_01_easy`. Get `machine_hall.zip` from the [ETH Research Collection](https://doi.org/10.3929/ethz-b-000690084), and unpack `MH_01_easy.zip` from it into `datasets/euroc/MH_01_easy/`, so that `datasets/euroc/MH_01_easy/mav0/` exists.

The simulator does not need to be running. The container does, and the display must allow its windows (`xhost +local:`, which `session.sh start` runs).

```bash
docker exec -it uav bash -c 'cd ~/ORB_SLAM3 && ./Examples/Stereo-Inertial/stereo_inertial_euroc \
    Vocabulary/ORBvoc.txt Examples/Stereo-Inertial/EuRoC.yaml \
    ~/datasets/euroc/MH_01_easy Examples/Stereo-Inertial/EuRoC_TimeStamps/MH01.txt mh01'
```

Two windows open. "Current Frame" shows the camera picture with the tracked corners. "Map Viewer" shows the 3D points and the drone's path as they are built. The run plays the recording once, about three minutes for `MH_01_easy`.

At the end it writes two files in `~/ORB_SLAM3/` inside the container: `f_mh01.txt` (one pose per frame) and `kf_mh01.txt` (one pose per keyframe). They are lost on `session.sh down`. Copy one out with `docker cp uav:/home/ubuntu/ORB_SLAM3/f_mh01.txt .`.

Known issue: after both files are written, the program exits with a segmentation fault. The files are complete.

## Running an experiment

An experiment is one file in `src/`. It runs a SLAM system several times on each recording and writes a results table. The first one is `baseline_viode.py`: ORB-SLAM3, stereo plus IMU, on EuRoC `MH_01_easy` and on VIODE's parking lot and city by day, each with no, few, some, and many moving cars.

```bash
scripts/session.sh run baseline_viode.py                                   # every recording, five runs each
scripts/session.sh run baseline_viode.py --runs 1 --only viode_parking_lot_high
```

The simulator does not need to be running, and no window opens. A run plays its recording at real speed, so the full experiment takes about 80 minutes. Use `--only` to run part of it. The status page takes each flight from the newest session that holds it.

Output goes to `results/baseline_viode/<start time>/`. The start time is the container's clock, which is UTC.

| File | Holds |
|---|---|
| `summary.csv` | One row per recording: runs, runs lost, runs timed out, median error, lowest, highest, and the published value. |
| `runs.csv` | One row per run: share of frames tracked, error, lost or not, timed out or not. |
| `runs/<recording>_<n>/` | What ORB-SLAM3 wrote for that run, and its log. Git-ignored. |

The error is ATE in metres. A run is lost when it writes no path, or tracks under 90% of the frames (D-15).

Known issue: ORB-SLAM3 sometimes hangs at start-up on VIODE (2 of 20 runs in the first experiment). The runner ends such a run at its timeout. It counts as lost and shows in the `timed_out` column.

### Before a timed run

Two things on the host decide whether an ORB-SLAM3 run works at all.

- **Display access.** No window opens, but ORB-SLAM3's hidden viewer still needs the display. After a reboot, run `xhost +local:` once (`session.sh start` does it). Without it ORB-SLAM3 dies within five seconds, and the experiment stops at that run and prints the end of its log, which reads `EGL init failed`. Any run that stops before its recording has played through and writes no path is treated this way: as a crash, never as a lost run.
- **Power mode.** A run plays its recording at real speed, so the CPU's speed is part of the measurement. In power-saver mode ORB-SLAM3 hung at start-up in 3 of 3 runs on 2026-10-13. The code does not check the mode. Timed experiments run under a performance hold, which lasts only while the command runs:

```bash
powerprofilesctl launch --profile performance -- scripts/session.sh run oracle_gate.py
```

### The experiments

Each takes `--only` to run part of it. Those with SLAM runs take `--runs`.

| File | Measures | SLAM runs |
|---|---|---|
| `baseline_viode.py` | ORB-SLAM3 as it is, on EuRoC `MH_01_easy` and the eight VIODE flights. | 45 |
| `baseline_kitti.py` | ORB-SLAM3 as it is, on two cameras with no IMU (D-36), on KITTI odometry drive 01. ORB-SLAM3 writes the left camera's path, so the true path is moved from the IMU to the left camera before scoring: the frame of KITTI's own poses and of the published numbers. `--their-settings` runs ORB-SLAM3's own `Examples_old/Stereo/KITTI00-02.yaml` in place of ours (pictures taken as already straight, no re-mapping) into `results/baseline_kitti_their_settings/`, still scored in the frame from ours. About 2 minutes a run. | 5 |
| `drift_kitti.py` | KITTI's own drift for the saved runs of a `baseline_kitti.py` session, given as its folder: from every 10th picture, stretches of 100 to 800 m, each stretch's error over its length, averaged. Translation in percent, rotation in degrees per 100 m, against KITTI's original `poses/01.txt`, beside ORB-SLAM2's printed 1.39 and 0.21. Writes `drift_runs.csv` and `drift_summary.csv` into that session folder. A run without a pose for every picture counts as lost. About 1 second. | none |
| `moving_share.py` | How much of each frame is moving car, by pixels and by corner points, from VIODE's true labels. Its `summary.csv` sets our pixel shares beside the ones printed in the VIODE paper. `frames.csv` has one row per frame. About 2 minutes. | none |
| `hiding_trial.py` | Four ways to hide a moving car on parking lot mid: flat grey or heavy blur, with the mask as it is or grown by 15 pixels. `border_corners.csv` counts the corner points on the hidden area and in a band of 10 pixels around its edge, before and after. `summary.csv` has the error for each. About 30 minutes. | 20 |
| `oracle_gate.py` | ORB-SLAM3 with the moving cars hidden by the true labels, on the eight VIODE flights. It uses the answer key, so its error is a ceiling for any gate and never a method's result. About 65 minutes. | 40 |
| `point_test_score.py` | Dynam-SLAM's test for moving points, with the true camera path, on EuRoC `MH_01_easy` and the eight VIODE flights. `summary.csv` has one row per recording and distance band: points, moving points, flags, recall, precision, F1, and still points flagged per 100, at the 95 and 99 percent cut-offs. `frames.csv` has one row per picture pair. About 15 minutes. `--motion imu` gives the test the camera motion from the IMU instead of the true path, and adds `motion.csv`: the motion's own error against the true path and how often it refreshed. | none |
| `region_score.py` | Our region gate (`ours/regions.py`), fed by their 1-pair test (`ours`) and by the test across 5 pictures (`ours_window`, `ours/window_test.py`), beside no gate, their gate, and the true labels, on the whole flight, or on the pictures chosen with `--at` (seconds from the first picture). The whole flight writes `summary.csv` (per gate: corners on cars in the crowded pictures, still corners left, still pixels hidden) and `worst.csv` (the ten worst pictures per measure), about 5 minutes for a parking lot flight. Per picture: corners in all and on moving cars after each gate (the ORB stand-in), and the share of car pixels and of still pixels each gate hides. Still pixels leave out the 15-pixel band around each car. The test gets the true camera motion (D-25). `pictures/` holds two check sheets per row, `_pair` and `_window`, each twelve stages on the real pictures in order: corners found, one corner's FAST test up close, corners followed, depth, their test, depth jumps, depth pieces, the neighbour vote, the piece decision, the grown area with the car's true outline, the picture ORB-SLAM3 is given, and the corners found again. Sheets are made only with `--at`, seconds for a few pictures. | none |
| `region_gate.py` | ORB-SLAM3 with our region gate's area hidden in both pictures. The right picture gets the left area shifted by each pixel's disparity; pixels with no depth take the nearest known disparity. `--test pair` (default) or `--test window` picks the test that feeds the gate. The test gets the true camera motion, so the error is a best case (D-25). Output in `results/region_gate_pair_true_motion/` or `results/region_gate_window_true_motion/`, with `hidden.csv`. The first 4 pictures of a flight get no hiding. About 15 minutes for one parking lot flight. | 5 per flight |
| `point_gate.py` | ORB-SLAM3 with the points flagged by Dynam-SLAM's test hidden, on the eight VIODE flights. Each flagged point hides a disc of 15 pixels in both pictures. The test gets the true camera motion, so the error is a best case for the test, never a flight result (D-23). `hidden.csv` has how many points were flagged and how much of each picture was hidden. Output in `results/point_gate_true_motion/`. About 70 minutes. | 40 |
| `rival_score.py` | Scores a session of rival runs made by `session.sh rival [--bags FOLDER] dynavins|vins_fusion RUNS PLACE_LEVEL...` (D-51, D-53): each run is a fresh `rival` container that plays one VIODE bag (the original, or from `--bags`, such as our masked copies, D-54; the session's `bags.txt` names the folder) at real speed into DynaVINS or VINS-Fusion, both reading DynaVINS's own VIODE file, changed only in where it writes. Give it the session folder as the container sees it, e.g. `/home/ubuntu/results/rival_dynavins/<session>`. Scored as D-15, lost by D-52: under 90 percent of the pictures the rival is set to process (half of VIODE's, at its `freq: 10`). Writes `runs.csv` and `summary.csv` there. A run takes about the flight's length plus 15 seconds. | 10 per flight, by `session.sh rival` |
| `masked_bag.py` | Not an experiment: writes a copy of a VIODE bag with a masked recording's pictures in place of both cameras' (D-54), so a rival that reads only bags sees our masks. Every other message, bag time and message definition is copied unchanged. Takes the original bag, a recording kept by `region_gate.py --keep`, and the new bag's path, all as the container sees them (`/home/ubuntu/...`; the host shell turns `~` into the host's home). About 1 minute and 5 GB a VIODE flight. Checked in `results/probes/2026-11-03_masked_bag/`. The masked parking lot bags are in `results/masked_bags/2026-11-03/`; play them with `session.sh rival --bags results/masked_bags/2026-11-03 dynavins RUNS PLACE_LEVEL...`. | none |

`hiding_trial.py`, `oracle_gate.py`, `point_gate.py`, and `region_gate.py` write each flight again with the cars hidden, under the session's `runs/_recordings/`. A copy is about as large as the flight itself: 0.8 GB for a parking lot flight. They delete those copies when they end. `--keep` leaves them.

### Getting VIODE

1. Download `parking_lot.zip` (3.3 GB) and `city_day.zip` (5.9 GB) from [Zenodo](https://doi.org/10.5281/zenodo.4568610) into `datasets/viode/`.
2. Unpack each with `unzip` into `datasets/viode/bags/`. Each holds four bags of 5.2 to 5.8 GB. Python's `zipfile` cannot read the parking lot archive (Deflate64).
3. Convert each bag to the EuRoC folder layout. The container reads `datasets/` read-only, so the converter writes through a second mount:

```bash
for pair in 0_none:none 1_low:low 2_mid:mid 3_high:high; do
    docker compose run --rm --no-TTY --volume "$PWD/datasets:/home/ubuntu/datasets_rw" uav \
        python3 /home/ubuntu/src/viode.py \
        /home/ubuntu/datasets/viode/bags/parking_lot/${pair%%:*}.bag \
        /home/ubuntu/datasets_rw/viode/parking_lot/${pair##*:}
done
```

For city by day, replace `parking_lot` with `city_day` in both paths. A converted parking lot flight is about 0.9 GB with 1,192 picture pairs. A city by day flight is about 1.6 GB with 1,328. Pictures come at 20 a second and IMU rows at 200 a second, with the true path.

4. For the experiments that use the true labels, add VIODE's label lists and label pictures. Save `rgb_ids.txt`, `vehicle_ids_parking_lot.txt`, and `vehicle_ids_city_day.txt` from the `segmentation/` folder of [kminoda/VIODE](https://github.com/kminoda/VIODE) at commit `f86c331` into `datasets/viode/segmentation/`. Then pull the label pictures out of each bag into the flight already converted:

```bash
for pair in 0_none:none 1_low:low 2_mid:mid 3_high:high; do
    docker compose run --rm --no-TTY --volume "$PWD/datasets:/home/ubuntu/datasets_rw" uav \
        python3 /home/ubuntu/src/viode.py --labels-only \
        /home/ubuntu/datasets/viode/bags/parking_lot/${pair%%:*}.bag \
        /home/ubuntu/datasets_rw/viode/parking_lot/${pair##*:}
done
```

A label picture is the camera picture with every object painted in its own flat colour. One is written for each camera picture, into `mav0/seg0/data/` and `mav0/seg1/data/`, under the same time stamp. That adds 26 MB per camera to a parking lot flight and 37 MB to a city by day flight, and takes about 10 seconds a bag. The pass refuses to run on a flight that already has label pictures.

### Getting KITTI

Odometry drive 01 is raw drive `2011_10_03_drive_0042`, frames 0 to 1100 (the odometry development kit's readme). KITTI needs a free account at [cvlibs.net](https://www.cvlibs.net/datasets/kitti/).

1. Download into `datasets/kitti/downloads/`: from the raw data page, the drive's synced+rectified data (4.2 GB) and unsynced+unrectified data (6.3 GB, the only one with the 100 Hz IMU) and the calibration of 2011_10_03; from the odometry page, the ground truth poses and the development kit.
2. Unpack. From the unsynced download only the IMU and the time stamps are needed:

```bash
cd datasets/kitti
unzip -q downloads/2011_10_03_calib.zip -d raw
unzip -q downloads/2011_10_03_drive_0042_sync.zip -d raw
unzip -q downloads/2011_10_03_drive_0042_extract.zip '2011_10_03/2011_10_03_drive_0042_extract/oxts/*' \
    '2011_10_03/2011_10_03_drive_0042_extract/*/timestamps*.txt' -d raw
unzip -q downloads/data_odometry_poses.zip -d odometry
unzip -q downloads/devkit_odometry.zip -d odometry
cd ../..
```

3. Convert, through the same writable second mount as VIODE:

```bash
docker compose run --rm --no-TTY --volume "$PWD/datasets:/home/ubuntu/datasets_rw" uav \
    python3 /home/ubuntu/src/kitti.py \
    /home/ubuntu/datasets/kitti/raw/2011_10_03 2011_10_03_drive_0042 \
    /home/ubuntu/datasets_rw/kitti/odometry_01 \
    --poses /home/ubuntu/datasets/kitti/odometry/dataset/poses/01.txt
```

It writes 1,101 picture pairs, 12,193 IMU rows, and 1,101 true poses (517 MB) in about 7 seconds, and prints the left camera's place in the IMU, which `src/settings/kitti_2011_10_03_stereo.yaml` holds as `IMU.T_b_c1`. Pictures come about 9.65 a second, IMU rows 100 a second. The true poses are KITTI's camera poses moved to the IMU. The drive holds one IMU record twice, out of order; the converter drops the copy. The IMU's time stamps run about 50 ms late against the pictures and the true path (F5-T1-S2); the converter moves them earlier by the offset measured for each drive (`IMU_LATE_MS` in `src/kitti.py`, D-38) and says when a drive has none measured.

#### S6's drive: raw 2011_10_03_drive_0047 (KITTI tracking 0020)

A motorway in a traffic jam, 837 pictures, with 3D boxes from KITTI's tracking release (D-47). Its calibration is drive 01's. From KITTI's file store, `https://s3.eu-central-1.amazonaws.com/avg-kitti/`: `raw_data/2011_10_03_drive_0047/2011_10_03_drive_0047_sync.zip` (3.1 GB) and `..._extract.zip` (4.6 GB, the IMU), and `data_tracking_label_2.zip`, `data_tracking_oxts.zip`, `data_tracking_calib.zip` (11 MB together), all into `datasets/kitti/downloads/`. Unpack as above (drive `0047`), the three tracking zips into `datasets/kitti/tracking/`. With no `--poses`, the true path is the drive's synced GPS/IMU record of each picture:

```bash
docker compose run --rm --no-TTY --volume "$PWD/datasets:/home/ubuntu/datasets_rw" uav \
    python3 /home/ubuntu/src/kitti.py \
    /home/ubuntu/datasets/kitti/raw/2011_10_03 2011_10_03_drive_0047 \
    /home/ubuntu/datasets_rw/kitti/drive_0047
```

It writes 837 picture pairs, 8,737 IMU rows, and 837 true poses (358 MB) in about 3 seconds.

## The pages

Two pages, built into `pages/` (D-17). Each has a link to the other at the top. Both are git-ignored: they are build outputs.

### The status page

One page that shows the target, the milestones, every result so far, and what is left to improve (D-16).

```bash
scripts/session.sh page status     # writes pages/status.html
xdg-open pages/status.html
```

Rebuild it after an experiment, or after editing `pages/goals.toml`. The measured numbers are read from the newest session of each experiment in `results/`. The section "Our gate against theirs, without SLAM" reads the newest whole-flight `results/region_score/` summary of each flight: one table per flight, one row per gate. Everything else on the page is typed in `pages/goals.toml`.

### The literature page

One page that shows every paper on file: what goes in, the trick, the cost, where it breaks, and what we take from it. It also lists the lessons that several papers share, and the papers not read yet.

```bash
scripts/session.sh page literature     # writes pages/literature.html
xdg-open pages/literature.html
```

Rebuild it after editing `literature/papers.toml`. That file is the literature matrix: one entry per paper, written from the paper's own PDF, with a note on how far the paper was read. Save a paper's PDF in `literature/` before adding its entry. The page links to each PDF on disk.

## Writing the paper

The paper is LaTeX in `paper/`, in Elsevier's class `elsarticle` for Robotics and Autonomous Systems (D-40). LaTeX runs in its own small image, not the bench image and not the host (D-41).

```bash
scripts/session.sh paper     # writes paper/build/main.pdf
```

The first build creates the image if it is missing (about 150 MB to download). Each build runs `latexmk` in a fresh container with no network. The options live in `paper/.latexmkrc`, so the command and the editor build the same way. `paper/` is mounted at its own host path, so error lines and SyncTeX (click in the PDF to jump to the source) point to the real files.

In VS Code, the LaTeX Workshop extension builds on each save of a `.tex` file through the same command and shows the PDF in a tab. Its settings are in the workspace's `.vscode/settings.json`, outside this repo. References go in `paper/references.bib`; check each entry against the paper itself before citing it.

## Licence

The code is under the MIT licence (`LICENSE`, D-63). VIODE, EuRoC and KITTI keep their own licences and are not in this repository.
