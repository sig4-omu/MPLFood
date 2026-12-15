#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY="${ROOT}/third_party"
OMNI_DIR="${THIRD_PARTY}/OmniFood8K-food"
OMNI_COMMIT="a12dcc26d45a2a548f3a79ecde8f1e49c83470a3"
CONVNEXT_SHA256="e891e213cef59c33c099b502ec2adbad7e0d02b6c1ea2847127a3d0f00a88395"
SWIN_SHA256="70812ab6b0a7a38712409d13976df9431632466eaacf991d5e90d9a1e91f3ab1"

WITH_OMNI_WEIGHTS=0
if [[ "${1:-}" == "--with-omni-weights" ]]; then
    WITH_OMNI_WEIGHTS=1
elif [[ $# -gt 0 ]]; then
    echo "usage: $0 [--with-omni-weights]" >&2
    exit 2
fi

mkdir -p "${THIRD_PARTY}"

checkout() {
    local url="$1"
    local target="$2"
    local commit="$3"
    if [[ ! -d "${target}/.git" ]]; then
        git clone "${url}" "${target}"
    fi
    git -C "${target}" fetch --quiet origin "${commit}"
    git -C "${target}" checkout --quiet --detach "${commit}"
    local actual
    actual="$(git -C "${target}" rev-parse HEAD)"
    [[ "${actual}" == "${commit}" ]] || {
        echo "commit verification failed for ${target}: ${actual}" >&2
        exit 1
    }
    echo "Pinned $(basename "${target}") at ${actual}"
}

checkout \
    "https://github.com/yudongjian/OmniFood8K-food.git" \
    "${OMNI_DIR}" \
    "${OMNI_COMMIT}"

if [[ "${WITH_OMNI_WEIGHTS}" -eq 1 ]]; then
    if ! command -v gdown >/dev/null 2>&1; then
        echo "gdown is required for --with-omni-weights." >&2
        echo "Install it with: python -m pip install gdown==5.2.0" >&2
        exit 1
    fi
    mkdir -p "${OMNI_DIR}/pth"
    # Download only the two files used by train_nutrition.py. The shared
    # folder also contains an unrelated multi-gigabyte CLIP archive.
    gdown "1IGSqbtUgO-J6rj-6ZiMOqrJurSJmiYGV" \
        -O "${OMNI_DIR}/pth/convnext_small_22k_1k_384.pth"
    gdown "1QW2gcIZhd7CraL3MXwD7LVAwh4Khxnjq" \
        -O "${OMNI_DIR}/pth/swin_base_patch4_window12_384_22k.pth"
    echo "${CONVNEXT_SHA256}  ${OMNI_DIR}/pth/convnext_small_22k_1k_384.pth" |
        sha256sum --check -
    echo "${SWIN_SHA256}  ${OMNI_DIR}/pth/swin_base_patch4_window12_384_22k.pth" |
        sha256sum --check -
fi

echo "Source checkout complete."
echo "Omni weights expected at:"
echo "  ${OMNI_DIR}/pth/swin_base_patch4_window12_384_22k.pth"
echo "  ${OMNI_DIR}/pth/convnext_small_22k_1k_384.pth"
