#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat <<'EOF'
Usage:
  bash mctt.sh install
  bash mctt.sh prepare-data [data_root] [--skip-test]
  bash mctt.sh train <config_or_alias> [extra train args...]
  bash mctt.sh train-dist <config_or_alias> <gpus> [extra train args...]
  bash mctt.sh test <config_or_alias> <checkpoint> [output_dir] [extra test args...]

Config aliases:
  detr3d     -> plugin/configs/mctt_detr3d.py
  pp-detr3d  -> plugin/configs/mctt_pp_detr3d.py
EOF
}

resolve_config() {
    local config="$1"
    case "$config" in
        detr3d)
            echo "$ROOT_DIR/plugin/configs/mctt_detr3d.py"
            ;;
        pp-detr3d)
            echo "$ROOT_DIR/plugin/configs/mctt_pp_detr3d.py"
            ;;
        *)
            if [[ "$config" = /* ]]; then
                echo "$config"
            else
                echo "$ROOT_DIR/$config"
            fi
            ;;
    esac
}

require_args() {
    local expected="$1"
    local actual="$2"
    local message="$3"
    if (( actual < expected )); then
        echo "$message" >&2
        usage >&2
        exit 1
    fi
}

append_default_seed() {
    local has_seed=0
    for arg in "$@"; do
        if [[ "$arg" == "--seed" || "$arg" == --seed=* ]]; then
            has_seed=1
            break
        fi
    done

    if (( has_seed )); then
        printf '%s\n' "$@"
    else
        printf '%s\n' "$@" --seed 52
    fi
}

normalize_public_args() {
    local normalized=()
    local arg

    while (( $# > 0 )); do
        arg="$1"
        case "$arg" in
            --work_file|--work-file)
                normalized+=("--work_file")
                shift
                if (( $# > 0 )); then
                    normalized+=("$1")
                    shift
                fi
                ;;
            --work-dir)
                normalized+=("--work_file")
                shift
                if (( $# > 0 )); then
                    normalized+=("$1")
                    shift
                fi
                ;;
            --work_file=*|--work-file=*)
                normalized+=("--work_file=${arg#*=}")
                shift
                ;;
            --work-dir=*)
                normalized+=("--work_file=${arg#*=}")
                shift
                ;;
            *)
                normalized+=("$arg")
                shift
                ;;
        esac
    done

    printf '%s\n' "${normalized[@]}"
}

command="${1:-}"
if [[ -z "$command" ]]; then
    usage
    exit 1
fi
shift || true

case "$command" in
    install)
        pip install -e "$ROOT_DIR/mmdetection3d"
        pip install -e "$ROOT_DIR"
        pip install numpy==1.21.0
        ;;
    prepare-data)
        data_root="${1:-data/nuscenes}"
        if [[ $# -gt 0 ]]; then
            shift
        fi
        python "$ROOT_DIR/tools/data_converter/nusc_track.py" "$data_root" "$@"
        ;;
    train)
        require_args 1 "$#" "train requires: <config_or_alias> [extra train args...]"
        config_path="$(resolve_config "$1")"
        shift
        mapfile -t train_args < <(normalize_public_args "$@")
        mapfile -t train_args < <(append_default_seed "${train_args[@]}")
        python "$ROOT_DIR/tools/train_tracker.py" "$config_path" "${train_args[@]}"
        ;;
    train-dist)
        require_args 2 "$#" "train-dist requires: <config_or_alias> <gpus> [extra train args...]"
        config_path="$(resolve_config "$1")"
        gpus="$2"
        shift 2
        mapfile -t train_dist_args < <(normalize_public_args "$@")
        mapfile -t train_dist_args < <(append_default_seed "${train_dist_args[@]}")
        bash "$ROOT_DIR/tools/dist_train_tracker.sh" "$config_path" "$gpus" "${train_dist_args[@]}"
        ;;
    test)
        require_args 2 "$#" "test requires: <config_or_alias> <checkpoint> [output_dir] [extra test args...]"
        config_path="$(resolve_config "$1")"
        checkpoint="$2"
        output_dir="work_files/results"
        shift 2
        if [[ $# -gt 0 && "$1" != --* ]]; then
            output_dir="$1"
            shift
        fi
        mapfile -t test_args < <(normalize_public_args "$@")
        mapfile -t test_args < <(append_default_seed "${test_args[@]}")
        python "$ROOT_DIR/tools/test.py" "$config_path" "$checkpoint" --out "$output_dir" "${test_args[@]}"
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        echo "Unknown command: $command" >&2
        usage >&2
        exit 1
        ;;
esac
