#!/usr/bin/env bash
# runs the container on the test input
set -euo pipefail

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
DOCKER_IMAGE_TAG="owl_algorithm"
CONTAINER_NAME="owl_algorithm_container"

INPUT_DIR="${SCRIPT_DIR}/test/input"
OUTPUT_DIR="${SCRIPT_DIR}/test/output"

STAGING_INPUT_DIR="${SCRIPT_DIR}/test/.staging_input"
STAGING_OUTPUT_DIR="${SCRIPT_DIR}/test/.staging_output"

HEALTH_CHECK_MAX_ATTEMPTS=30
HEALTH_CHECK_DELAY_SECONDS=5
HEALTH_CHECK_TIMEOUT_SECONDS=10

INVOKE_TIMEOUT_SECONDS=300

LOG_LINES_SHOWN=0
DOCKER_VOLUME_TAG=""
DOCKER_NETWORK_TAG=""
TESTER_NAME=""
CONTAINER_PORT=4743
BASE_URL=""
GPU_ARGS=""


main() {
    setup
    trap cleanup EXIT

    build_container
    start_container

    check_health


    provision "interf0"
    invoke
    collect_output "interf0"


    log "Save this image for uploading via ./do_save.sh"
}


log() {
    local message="$1"
    local level="${2:-info}"
    if [[ -t 1 ]]; then
        case "$level" in
            info)    printf "\e[38;2;36;150;237m> %s\e[0m\n" "$message" ;;
            warning) printf "\e[38;2;255;200;0m> %s\e[0m\n" "$message" ;;
            error)   printf "\e[38;2;255;50;50m> %s\e[0m\n" "$message" ;;
            *)       printf "\e[38;2;36;150;237m> %s\e[0m\n" "$message" ;;
        esac
    else
        printf "%s\n" "$message"
    fi
}

setup() {
    log "Setup ..."

    chmod -R -f o+rX "$INPUT_DIR" "${SCRIPT_DIR}/model"

    export DOCKER_CLI_HINTS=false

    if docker info 2>/dev/null | grep -q "Runtimes:.*nvidia"; then
        GPU_ARGS="--gpus all"
        log "NVIDIA runtime detected — enabling GPU access"
    else
        GPU_ARGS=""
        log "No NVIDIA runtime detected — running on CPU (this is fine for testing)" warning
    fi

    rm -rf "$STAGING_INPUT_DIR" "$STAGING_OUTPUT_DIR"
    mkdir -m o+rwX "$STAGING_INPUT_DIR"
    mkdir -m o+rwX "$STAGING_OUTPUT_DIR"

    DOCKER_VOLUME_TAG="${DOCKER_IMAGE_TAG}-scratch"
    docker volume create "$DOCKER_VOLUME_TAG" > /dev/null

    BASE_URL="http://${CONTAINER_NAME}:${CONTAINER_PORT}"

    DOCKER_NETWORK_TAG="${DOCKER_IMAGE_TAG}-isolated"
    docker network create --internal "$DOCKER_NETWORK_TAG" > /dev/null

    TESTER_NAME="${DOCKER_IMAGE_TAG}-tester"
    docker run --detach --name "$TESTER_NAME" \
        --network "$DOCKER_NETWORK_TAG" \
        curlimages/curl:latest sleep infinity > /dev/null 2>&1
}

cleanup() {
    log "Cleanup ..."

    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
    docker rm -f "$TESTER_NAME" >/dev/null 2>&1 || true
    log "Containers stopped"

    rm -rf "$STAGING_INPUT_DIR"
    docker run --rm --platform=linux/amd64 --quiet --user root \
        --volume "$STAGING_OUTPUT_DIR":/output \
        --entrypoint /bin/sh \
        $DOCKER_IMAGE_TAG \
        -c "rm -rf /output/* || true" 2>/dev/null || true
    rm -rf "$STAGING_OUTPUT_DIR"

    docker volume rm "$DOCKER_VOLUME_TAG" > /dev/null 2>&1 || true
    docker network rm "$DOCKER_NETWORK_TAG" > /dev/null 2>&1 || true
}

build_container() {
    log "(Re)build the container"
    source "${SCRIPT_DIR}/do_build.sh"

    log "Verifying container labels"
    local api_method
    api_method=$(docker inspect \
        --format='{{index .Config.Labels "org.grand-challenge.api-method"}}' \
        "$DOCKER_IMAGE_TAG" 2>/dev/null || echo "")

    if [ "$api_method" != "invoke" ]; then
        log "ERROR: The container image is missing the required label:" error
        log "  LABEL org.grand-challenge.api-method=\"invoke\"" error
        log "" error
        log "Without this label, Grand Challenge will not recognize that your" error
        log "container implements the invoke API and will default to exec mode." error
        log "Please add this label to your Dockerfile." error
        exit 1
    fi
}

start_container() {
    log "Starting container"

    local docker_run_args=(
        --detach
        --name "$CONTAINER_NAME"
        ${GPU_ARGS:+$GPU_ARGS}
        --platform=linux/amd64
        --volume "${SCRIPT_DIR}/model":/opt/ml/model:ro
        --volume "$STAGING_INPUT_DIR":/input:ro
        --volume "$STAGING_OUTPUT_DIR":/output
        --volume "$DOCKER_VOLUME_TAG":/tmp
        --network "$DOCKER_NETWORK_TAG"
    )

    docker run "${docker_run_args[@]}" "$DOCKER_IMAGE_TAG" >/dev/null

    log "Container started; reachable from tester sidecar at ${BASE_URL}"
}

flush_docker_log() {
    local total_lines new_lines
    total_lines=$(docker logs "$CONTAINER_NAME" 2>&1 | wc -l)
    new_lines=$((total_lines - LOG_LINES_SHOWN))

    if (( new_lines > 0 )); then
        docker logs --timestamps --tail "$new_lines" "$CONTAINER_NAME"
    fi

    LOG_LINES_SHOWN=$total_lines
}

http_status() {
    local method="$1"
    local timeout_seconds="$2"
    local url="$3"

    docker exec "$TESTER_NAME" \
        curl -s -o /dev/null -w "%{http_code}" --max-time "$timeout_seconds" \
        -X "$method" "$url" \
      || echo "000"
}

check_health() {
    log "Waiting for health endpoint..."

    local status
    for ((i = 1; i <= HEALTH_CHECK_MAX_ATTEMPTS; i++)); do
        status=$(http_status "GET" "$HEALTH_CHECK_TIMEOUT_SECONDS" "${BASE_URL}/health")
        log "Health check attempt $i/${HEALTH_CHECK_MAX_ATTEMPTS} returned $status"

        if [[ "$status" == "200" ]]; then
            log "API healthy"
            flush_docker_log
            return 0
        fi

        if [[ "$status" == "302" ]]; then
            log "Health endpoint returned HTTP 302 — failing" error
            flush_docker_log
            return 1
        fi

        log "Retrying in ${HEALTH_CHECK_DELAY_SECONDS}s"
        sleep "$HEALTH_CHECK_DELAY_SECONDS"
    done

    log "Health endpoint never returned HTTP 200" error
    flush_docker_log
    return 1
}

provision() {
    local interface_dir="$1"
    log "Provisioning input for ${interface_dir}"

    docker exec --user root "$CONTAINER_NAME" /bin/sh -c "rm -rf /output/*"

    rm -rf "${STAGING_INPUT_DIR:?}"/*
    cp -rl "${INPUT_DIR}/${interface_dir}/." "$STAGING_INPUT_DIR/"
}

invoke() {
    log "Calling invoke endpoint..."

    local status
    status=$(http_status "POST" "$INVOKE_TIMEOUT_SECONDS" "${BASE_URL}/invoke")
    flush_docker_log

    if [ "$status" != "201" ]; then
        log "Invoke failed (expected HTTP 201 Created, got $status)" error
        exit 1
    fi

    log "Invoke completed"
}

collect_output() {
    local interface_dir="$1"
    local destination="${OUTPUT_DIR}/${interface_dir}"
    log "Collecting output for ${interface_dir}"

    if [ -d "$destination" ]; then
        docker run --rm --platform=linux/amd64 --quiet --user root \
            --volume "$destination":/output \
            --entrypoint /bin/sh \
            $DOCKER_IMAGE_TAG \
            -c "rm -rf /output/* || true"
    else
        mkdir -p -m o+rwX "$destination"
    fi

    docker exec --user root "$CONTAINER_NAME" \
        /bin/sh -c "chmod -R -f o+rX /output/*"

    cp -r "$STAGING_OUTPUT_DIR/." "${destination}/"
    log "Wrote results to ${OUTPUT_DIR}/"
}


main
