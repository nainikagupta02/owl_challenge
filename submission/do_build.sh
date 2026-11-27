#!/usr/bin/env bash
# builds the container
set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
REPO_ROOT=$( cd -- "${SCRIPT_DIR}/.." &> /dev/null && pwd )
DOCKER_IMAGE_TAG="owl_algorithm"

docker build \
  --platform=linux/amd64 \
  --tag "$DOCKER_IMAGE_TAG"  \
  --file "${SCRIPT_DIR}/Dockerfile" \
  ${DOCKER_QUIET_BUILD:+--quiet} \
  "$REPO_ROOT" 2>&1
