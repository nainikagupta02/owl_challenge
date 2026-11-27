#!/usr/bin/env bash
# saves the container image as a tarball
set -euo pipefail

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
DOCKER_IMAGE_TAG="owl_algorithm"

export DOCKER_CLI_HINTS=false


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


log "(Re)build the image"
export DOCKER_QUIET_BUILD=1
source "${SCRIPT_DIR}/do_build.sh"

build_timestamp=$( docker inspect --format='{{ .Created }}' "$DOCKER_IMAGE_TAG")

if [ -z "$build_timestamp" ]; then
    log "Error: Failed to retrieve build information for container $DOCKER_IMAGE_TAG"
    exit 1
fi

formatted_build_info=$(echo "$build_timestamp" | sed -E 's/(.*)T(.*)\..*Z/\1_\2/' | sed 's/[-,:]/-/g')

output_filename="${DOCKER_IMAGE_TAG}_${formatted_build_info}.tar.gz"
output_path="${SCRIPT_DIR}/$output_filename"

log "Saving the image (this can take a while)"
docker save "$DOCKER_IMAGE_TAG" | gzip -c > "$output_path"
log "Saved as: ${output_filename}"

log "Packing the model (this can take a while)"
output_tarball_name="${SCRIPT_DIR}/model.tar.gz"
tar -czf "$output_tarball_name" -C "${SCRIPT_DIR}/model" .
log "Saved as: model.tar.gz"

log "IMPORTANT: Please upload the model.tar.gz as a separate Model to your Algorithm!" warning
