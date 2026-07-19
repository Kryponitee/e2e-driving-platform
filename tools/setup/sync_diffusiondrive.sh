#!/usr/bin/env bash

set -euo pipefail

DIFFUSIONDRIVE_REPOSITORY="https://github.com/hustvl/DiffusionDrive.git"
DIFFUSIONDRIVE_COMMIT="9b52ed0ec06b073d82d6f392ab084c7b301c8681"
DIFFUSIONDRIVE_ARCHIVE="https://codeload.github.com/hustvl/DiffusionDrive/tar.gz/${DIFFUSIONDRIVE_COMMIT}"
DIFFUSIONDRIVE_ARCHIVE_SHA256="a8f44e44a419188c8d8037992864a22d1f940e8b353c091662cbfccdd22e8af0"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
CHECKOUT_ROOT="${REPOSITORY_ROOT}/third_party/checkouts"
TARGET="${CHECKOUT_ROOT}/DiffusionDrive-official"
REVISION_MARKER="${TARGET}/.e2e-pinned-commit"

mkdir -p "${CHECKOUT_ROOT}"

if [[ ! -e "${TARGET}" ]]; then
  printf 'Trying Git clone with a bounded timeout...\n'
  if ! timeout "${GIT_CLONE_TIMEOUT:-60}" \
    git -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=30 \
    clone "${DIFFUSIONDRIVE_REPOSITORY}" "${TARGET}"; then
    printf 'Git clone was unavailable; using the SHA-256 pinned GitHub archive.\n'
    rm -rf -- "${TARGET}"
    archive_path="$(mktemp "${CHECKOUT_ROOT}/diffusiondrive.XXXXXX.tar.gz")"
    extract_root="$(mktemp -d "${CHECKOUT_ROOT}/diffusiondrive.XXXXXX")"
    trap 'rm -rf -- "${archive_path:-}" "${extract_root:-}"' EXIT
    curl --fail --location --retry 2 --connect-timeout 15 --max-time 180 \
      "${DIFFUSIONDRIVE_ARCHIVE}" --output "${archive_path}"
    actual_archive_sha256="$(sha256sum "${archive_path}" | cut -d ' ' -f 1)"
    if [[ "${actual_archive_sha256}" != "${DIFFUSIONDRIVE_ARCHIVE_SHA256}" ]]; then
      echo "DiffusionDrive archive checksum mismatch: ${actual_archive_sha256}" >&2
      exit 2
    fi
    mkdir "${extract_root}/source"
    tar --extract --gzip --file "${archive_path}" \
      --strip-components=1 --directory "${extract_root}/source"
    printf '%s\n' "${DIFFUSIONDRIVE_COMMIT}" \
      > "${extract_root}/source/.e2e-pinned-commit"
    mv "${extract_root}/source" "${TARGET}"
    rm -rf -- "${archive_path}" "${extract_root}"
    trap - EXIT
  fi
fi

if [[ -d "${TARGET}/.git" ]]; then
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
  checkout_mode="git"
elif [[ -f "${REVISION_MARKER}" && -d "${TARGET}/navsim" ]]; then
  actual_commit="$(tr -d '[:space:]' < "${REVISION_MARKER}")"
  checkout_mode="verified-archive"
else
  echo "Target is neither a Git checkout nor a verified archive: ${TARGET}" >&2
  exit 2
fi

if [[ "${actual_commit}" != "${DIFFUSIONDRIVE_COMMIT}" ]]; then
  echo "Checkout verification failed: ${actual_commit}" >&2
  exit 2
fi

printf 'DiffusionDrive checkout ready:\n'
printf '  path: %s\n' "${TARGET}"
printf '  commit: %s\n' "${actual_commit}"
printf '  mode: %s\n' "${checkout_mode}"
