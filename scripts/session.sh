#!/usr/bin/env bash
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
readonly REPO_DIR
readonly CONTAINER=uav
readonly SIMULATOR=sim
readonly AGENT=agent
readonly NOTEBOOK=notebook
readonly SIMULATOR_TARGET=gz_x500_mono_cam
readonly AGENT_PORT=8888
readonly NOTEBOOK_PORT=8890
readonly NOTEBOOK_FILE=notebooks/step_by_step.ipynb
readonly NOTEBOOK_TIMEOUT_S=60
readonly PAPER_DIR="$REPO_DIR/paper"
readonly READY_TIMEOUT_S=180
readonly PX4_DIR=/home/ubuntu/PX4-Autopilot
readonly PX4_BIN="$PX4_DIR/build/px4_sitl_default/bin"
readonly ROS_ENV='source /opt/ros/jazzy/setup.bash && source ~/uav_ws/install/setup.bash'
readonly RIVAL_TIMEOUT_S=300

TERMINAL_FLAG=()
if [[ -t 0 && -t 1 ]]; then
    TERMINAL_FLAG=(--tty)
fi
readonly TERMINAL_FLAG

usage() {
    cat <<EOF
Usage: session.sh COMMAND

  start [--headless] [--world NAME]   start the container, the agent, and the simulator
  stop                                stop the simulator and the agent
  down                                stop, then remove the container
  status                              show what is running
  logs sim|agent|notebook             follow a log (leave: Ctrl+C)
  attach sim|agent|notebook           open a tmux session (leave: Ctrl+b d)
  run FILE [ARGS]                     run a file from src/ in the container
  page status|literature              build a page in pages/
  notebook [stop]                     start JupyterLab and print its address, or stop it
  paper                               build paper/main.tex into paper/build/main.pdf
  rival [--bags FOLDER] dynavins|vins_fusion RUNS PLACE_LEVEL...
                                      run a rival on VIODE bags, e.g. rival dynavins 10 parking_lot_mid;
                                      --bags plays the bags in FOLDER (under datasets/ or results/) instead
EOF
}

fail() {
    echo "session.sh: $*" >&2
    exit 1
}

compose() {
    docker compose --file "$REPO_DIR/docker-compose.yml" "$@"
}

in_container() {
    docker exec "$CONTAINER" bash -c "$1"
}

log_path() {
    echo "/tmp/$1.log"
}

container_is_running() {
    [[ "$(docker inspect --format '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" == true ]]
}

require_container() {
    container_is_running || fail "the container is not running. Run: session.sh start"
}

session_is_running() {
    docker exec "$CONTAINER" tmux has-session -t "$1" 2>/dev/null
}

require_session_name() {
    case ${1:-} in
        "$SIMULATOR" | "$AGENT" | "$NOTEBOOK") ;;
        *) fail "expected '$SIMULATOR', '$AGENT', or '$NOTEBOOK', got '${1:-}'" ;;
    esac
}

allow_gui_windows() {
    [[ -n "${DISPLAY:-}" ]] || fail "DISPLAY is not set. Use --headless, or run from a desktop session."
    xhost +local: >/dev/null
}

require_world() {
    local world=$1 worlds_dir="$PX4_DIR/Tools/simulation/gz/worlds"
    in_container "test -f $worlds_dir/$world.sdf" && return
    echo "Available worlds:" >&2
    in_container "ls $worlds_dir | sed -n 's/\.sdf$//p' | tr '\n' ' '" >&2
    echo >&2
    fail "unknown world: $world"
}

end_simulator_processes() {
    local processes="[g]z sim|bin/[p]x4\$"
    in_container "
        pkill -f '$processes'
        for attempt in {1..20}; do
            pgrep -f '$processes' >/dev/null || exit 0
            sleep 0.5
        done
        pkill --signal KILL -f '$processes'
    " || true
}

start_agent() {
    if session_is_running "$AGENT"; then
        return
    fi
    in_container "tmux new-session -d -s $AGENT \
        'MicroXRCEAgent udp4 -p $AGENT_PORT 2>&1 | tee $(log_path "$AGENT")'"
}

start_simulator() {
    local world=$1 headless=$2
    if session_is_running "$SIMULATOR"; then
        echo "The simulator is already running. Stop it first to change the world or headless mode."
        return
    fi

    local environment="PX4_GZ_WORLD=$world"
    if ((headless)); then
        environment+=" HEADLESS=1"
    fi

    end_simulator_processes
    in_container "tmux new-session -d -s $SIMULATOR \
        'cd $PX4_DIR && $environment make px4_sitl $SIMULATOR_TARGET 2>&1 | tee $(log_path "$SIMULATOR")'"
}

px4_is_connected_to_agent() {
    in_container "timeout 5 $PX4_BIN/px4-uxrce_dds_client status 2>/dev/null | grep -q 'timesync converged: true'"
}

fmu_topic_count() {
    local count
    count=$(in_container "$ROS_ENV && ros2 topic list 2>/dev/null | grep -c '^/fmu/out/'" 2>/dev/null) || true
    echo "${count:-0}"
}

fail_with_log() {
    local name=$1 reason=$2
    echo "Last lines of the $name log:" >&2
    in_container "tail --lines 15 $(log_path "$name")" >&2 || true
    fail "$reason"
}

wait_until_ready() {
    local deadline=$((SECONDS + READY_TIMEOUT_S))
    echo "Waiting for PX4 to reach the agent and for /fmu topics to flow"
    until px4_is_connected_to_agent && (($(fmu_topic_count) > 0)); do
        session_is_running "$SIMULATOR" || fail_with_log "$SIMULATOR" "the simulator exited during startup"
        session_is_running "$AGENT" || fail_with_log "$AGENT" "the agent exited during startup"
        ((SECONDS < deadline)) || fail_with_log "$SIMULATOR" "not ready after $READY_TIMEOUT_S s"
        sleep 2
    done
}

simulator_state() {
    session_is_running "$SIMULATOR" || {
        echo stopped
        return
    }
    local world
    world=$(in_container "timeout 5 gz topic -l 2>/dev/null | grep -m1 -oP '^/world/\K[^/]+'" || true)
    echo "running, world ${world:-not loaded yet}"
}

agent_state() {
    session_is_running "$AGENT" || {
        echo stopped
        return
    }
    if px4_is_connected_to_agent; then
        echo "running, PX4 connected"
    else
        echo "running, PX4 not connected"
    fi
}

arm_state() {
    in_container "timeout 5 $PX4_BIN/px4-commander status 2>/dev/null | grep -m1 -oE 'Armed|Disarmed'" || echo unknown
}

notebook_address() {
    in_container "python3 -m jupyter_server list 2>/dev/null \
        | grep -m1 -oE 'http://127\.0\.0\.1:$NOTEBOOK_PORT/\?token=[0-9a-f]+'" || true
}

notebook_state() {
    session_is_running "$NOTEBOOK" && echo "running on port $NOTEBOOK_PORT" || echo stopped
}

start() {
    local world=default headless=0
    while (($#)); do
        case $1 in
            --headless) headless=1 ;;
            --world)
                (($# >= 2)) || fail "--world needs a name"
                world=$2
                shift
                ;;
            *) fail "unknown option for start: $1" ;;
        esac
        shift
    done

    if ! ((headless)); then
        allow_gui_windows
    fi
    compose up --detach
    require_world "$world"
    start_agent
    start_simulator "$world" "$headless"
    wait_until_ready
    status
}

stop() {
    if ! container_is_running; then
        echo "The container is not running. Nothing to stop."
        return
    fi
    docker exec "$CONTAINER" tmux kill-session -t "$SIMULATOR" 2>/dev/null || true
    docker exec "$CONTAINER" tmux kill-session -t "$AGENT" 2>/dev/null || true
    end_simulator_processes
    echo "Simulator and agent stopped."
}

down() {
    stop
    compose down
}

status() {
    if ! container_is_running; then
        echo "container   stopped"
        return
    fi
    echo "container   running, memory $(docker stats "$CONTAINER" --no-stream --format '{{.MemUsage}}')"
    echo "simulator   $(simulator_state)"
    echo "agent       $(agent_state)"
    echo "notebook    $(notebook_state)"
    if session_is_running "$SIMULATOR"; then
        echo "ros2        $(fmu_topic_count) /fmu/out topics"
        echo "vehicle     $(arm_state)"
    fi
}

logs() {
    require_session_name "${1:-}"
    require_container
    in_container "test -f $(log_path "$1")" || fail "no $1 log yet. Run: session.sh start"
    docker exec --interactive "${TERMINAL_FLAG[@]}" "$CONTAINER" tail --lines 50 --follow "$(log_path "$1")"
}

attach() {
    require_session_name "${1:-}"
    require_container
    session_is_running "$1" || fail "$1 is not running. Run: session.sh start"
    docker exec --interactive --tty "$CONTAINER" tmux attach-session -t "$1"
}

run() {
    (($#)) || fail "run needs a file from src/"
    local file=$1
    shift
    [[ -f "$REPO_DIR/src/$file" ]] || fail "no such file: src/$file"
    require_container
    docker exec --interactive "${TERMINAL_FLAG[@]}" --env PYTHONUNBUFFERED=1 "$CONTAINER" \
        bash -c "$ROS_ENV && exec python3 ~/src/$file \"\$@\"" run "$@"
}

page() {
    local name=${1:-}
    [[ -n "$name" ]] || fail "page needs a name: status or literature"
    [[ -f "$REPO_DIR/pages/${name}_page.py" ]] || fail "no such page: pages/${name}_page.py"
    require_container
    in_container "test -f ~/pages/${name}_page.py" \
        || fail "the container does not see pages/. Recreate it: docker compose up --detach"
    docker exec --env PYTHONUNBUFFERED=1 "$CONTAINER" python3 "/home/ubuntu/pages/${name}_page.py"
    echo "Open it: xdg-open $REPO_DIR/pages/$name.html"
}

notebook() {
    require_container
    if [[ "${1:-}" == stop ]]; then
        docker exec "$CONTAINER" tmux kill-session -t "$NOTEBOOK" 2>/dev/null || true
        echo "JupyterLab stopped."
        return
    fi
    [[ -z "${1:-}" ]] || fail "unknown option for notebook: $1"
    in_container "test -d ~/notebooks" \
        || fail "the container does not see notebooks/. Recreate it: docker compose up --detach"
    if ! session_is_running "$NOTEBOOK"; then
        in_container "tmux new-session -d -s $NOTEBOOK \"bash -c '$ROS_ENV && python3 -m jupyterlab \
            --no-browser --ip=127.0.0.1 --port=$NOTEBOOK_PORT --port-retries=0 \
            --ServerApp.root_dir=/home/ubuntu 2>&1 | tee $(log_path "$NOTEBOOK")'\""
    fi
    local deadline=$((SECONDS + NOTEBOOK_TIMEOUT_S)) address=
    until [[ -n "$address" ]]; do
        session_is_running "$NOTEBOOK" || fail_with_log "$NOTEBOOK" "JupyterLab exited during startup"
        ((SECONDS < deadline)) || fail_with_log "$NOTEBOOK" "JupyterLab not ready after $NOTEBOOK_TIMEOUT_S s"
        sleep 1
        address=$(notebook_address)
    done
    echo "JupyterLab is running. Open in a browser:"
    echo "${address/\/\?token=//lab/tree/$NOTEBOOK_FILE?token=}"
}

paper() {
    [[ -z "${1:-}" ]] || fail "unknown option for paper: $1"
    [[ -f "$PAPER_DIR/main.tex" ]] || fail "no such file: paper/main.tex"
    # Mounted at its own host path, so error lines and SyncTeX name the real files (D-41)
    compose run --rm --no-TTY --volume "$PAPER_DIR:$PAPER_DIR" --workdir "$PAPER_DIR" paper latexmk
    echo "Open it: $PAPER_DIR/build/main.pdf"
}

# Each run gets a fresh rival container that plays one VIODE bag at real speed (D-51, D-53). Both systems read
# DynaVINS's own VIODE file, changed only in where it writes. --bags plays the bags of a folder under datasets/ or
# results/ laid out as datasets/viode/bags, such as our masked copies (D-54); the session's bags.txt names it.
# Score the session with: run rival_score.py FOLDER
rival() {
    local bags=datasets/viode/bags
    if [[ ${1:-} == --bags ]]; then
        (($# >= 2)) || fail "--bags needs a folder under datasets/ or results/"
        bags=${2%/}
        shift 2
    fi
    [[ $bags == datasets/* || $bags == results/* ]] || fail "--bags must be under datasets/ or results/: $bags"
    (($# >= 3)) || fail "rival needs: [--bags FOLDER] dynavins|vins_fusion RUNS PLACE_LEVEL..."
    local system=$1 runs=$2 workspace package
    shift 2
    case $system in
        dynavins) workspace=/catkin_ws package=dynaVINS ;;
        vins_fusion) workspace=/vins_ws package=vins ;;
        *) fail "unknown rival: $system" ;;
    esac
    local session
    session="rival_$system/$(date +%Y-%m-%d_%H%M%S)"
    local recording place level bag run
    for recording in "$@"; do
        place=${recording%_*} level=${recording##*_}
        case $level in
            none) bag=0_none ;; low) bag=1_low ;; mid) bag=2_mid ;; high) bag=3_high ;;
            *) fail "unknown VIODE level: $level" ;;
        esac
        [[ -f "$REPO_DIR/$bags/$place/$bag.bag" ]] || fail "no such bag: $bags/$place/$bag.bag"
        for ((run = 1; run <= runs; run++)); do
            local out="/results/$session/runs/viode_${recording}_$run"
            mkdir -p "$REPO_DIR/results/$session/runs/viode_${recording}_$run"
            echo "$bags" > "$REPO_DIR/results/$session/bags.txt"
            echo "$system viode_$recording run $run/$runs"
            compose --profile rival run --rm --no-TTY --user "$(id -u):$(id -g)" -e HOME=/tmp \
                -e OUT="$out" -e BAG="/$bags/$place/$bag.bag" -e WORKSPACE="$workspace" \
                -e PACKAGE="$package" -e TIMEOUT_S="$RIVAL_TIMEOUT_S" rival bash -c '
                source /opt/ros/melodic/setup.bash && source "$WORKSPACE/devel/setup.bash"
                export ROS_HOSTNAME=localhost ROS_MASTER_URI=http://localhost:11311
                mkdir -p /tmp/config && cp /catkin_ws/src/dynaVINS/config/viode/*.yaml /tmp/config/
                sed -i "s#^output_path:.*#output_path: \"$OUT\"#" /tmp/config/calibration_stereo.yaml
                roscore > "$OUT/roscore.log" 2>&1 &
                sleep 5
                rosrun "$PACKAGE" vins_node /tmp/config/calibration_stereo.yaml > "$OUT/node.log" 2>&1 &
                sleep 5
                timeout "$TIMEOUT_S" rosbag play --quiet "$BAG" > /dev/null || touch "$OUT/timed_out"
                sleep 5
                kill %2 %1 2> /dev/null
                wait'
        done
    done
    echo "Score it: session.sh run rival_score.py /home/ubuntu/results/$session"
}

main() {
    local action=${1:-help}
    if (($#)); then
        shift
    fi
    case $action in
        start | stop | down | status | logs | attach | run | page | notebook | paper | rival) "$action" "$@" ;;
        help | -h | --help) usage ;;
        *)
            usage >&2
            fail "unknown command: $action"
            ;;
    esac
}

main "$@"
