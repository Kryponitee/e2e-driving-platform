#!/usr/bin/env bash

set -euo pipefail

DIFFUSIONDRIVE_REPOSITORY="https://github.com/hustvl/DiffusionDrive.git"
DIFFUSIONDRIVE_COMMIT="9b52ed0ec06b073d82d6f392ab084c7b301c8681"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
CHECKOUT_ROOT="${REPOSITORY_ROOT}/third_party/checkouts"
TARGET="${CHECKOUT_ROOT}/DiffusionDrive-official"

mkdir -p "${CHECKOUT_ROOT}"

if [[ ! -e "${TARGET}" ]]; then
  git clone "${DIFFUSIONDRIVE_REPOSITORY}" "${TARGET}"
elif [[ ! -d "${TARGET}/.git" ]]; then
  echo "Target exists but is not a Git checkout: ${TARGET}" >&2
  exit 2
fi

origin_url="$(git -C "${TARGET}" remote get-url origin)"
if [[ "${origin_url}" != "${DIFFUSIONDRIVE_REPOSITORY}" ]]; then
  echo "Unexpected DiffusionDrive origin: ${origin_url}" >&2
  echo "Expected: ${DIFFUSIONDRIVE_REPOSITORY}" >&2
  exit 2
fi

if ! git -C "${TARGET}" diff --quiet || ! git -C "${TARGET}" diff --cached --quiet; then
  echo "DiffusionDrive checkout has tracked local changes; refusing to change its revision." >&2
  exit 2
fi

if [[ "${SYNC_FETCH:-0}" == "1" ]]; then
  git -C "${TARGET}" fetch --prune origin
fi

if ! git -C "${TARGET}" cat-file -e "${DIFFUSIONDRIVE_COMMIT}^{commit}" 2>/dev/null; then
  echo "Pinned commit is missing locally; fetching it from origin."
  git -C "${TARGET}" fetch origin "${DIFFUSIONDRIVE_COMMIT}"
fi

git -C "${TARGET}" checkout --detach "${DIFFUSIONDRIVE_COMMIT}"

actual_commit="$(git -C "${TARGET}" rev-parse HEAD)"
if [[ "${actual_commit}" != "${DIFFUSIONDRIVE_COMMIT}" ]]; then
  echo "Checkout verification failed: ${actual_commit}" >&2
  exit 2
fi

printf 'DiffusionDrive checkout ready:\n'
printf '  path: %s\n' "${TARGET}"
printf '  commit: %s\n' "${actual_commit}"
