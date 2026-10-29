#!/usr/bin/env bash
# =======================================================
# PX4-Autopilot setup for SITL simulation (called by setup_env.sh, and
# directly by docker/Dockerfile so PX4 changes don't invalidate the system
# layer).
#
#   1. PX4 ${PX4_VERSION} + the submodules SITL needs, as real git
#      checkouts at the pinned commits (see "Fetch strategy" below)
#   2. Tools/setup/ubuntu.sh --no-nuttx
#   3. add uORB topics the ROS 2 nodes need to PX4's DDS bridge list
#   4. make px4_sitl (again whenever step 3 changed the list)
#
# Usage: scripts/setup_px4.sh [--px4-dir DIR] [--fetch-only]
#   --px4-dir     checkout location (default: ~/PX4-Autopilot)
#   --fetch-only  stop after step 1
# Skips steps that are already done. Uses sudo (through ubuntu.sh).
#
# Fetch strategy: GitHub's git transport can be far slower than its tarball
# endpoint (measured 36 KB/s vs 830 KB/s), and a full PX4 clone over git
# dropped after 70 min. So each repo is fetched as
#   - git metadata only (--depth 1 --filter=blob:none: commit + trees, no
#     file contents), giving a real repo at the exact pinned commit, and
#   - file contents from codeload.github.com/<repo>/tar.gz/<sha>.
# PX4's build needs the git repo (version header from `git describe`, and a
# .git in every submodule it depends on).
# =======================================================
set -euo pipefail

PX4_VERSION=v1.16.2        # must stay on v1.16.x to match the px4_msgs submodule
PX4_URL=https://github.com/PX4/PX4-Autopilot.git
PX4_DIR="${HOME}/PX4-Autopilot"
FETCH_ONLY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --px4-dir)    PX4_DIR="$2"; shift ;;
        --fetch-only) FETCH_ONLY=1 ;;
        -h|--help)    sed -n '2,24p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

# For every git command below: HTTP/1.1 (HTTP/2 to github.com failed with
# "Failed sending HTTP2 data" on slow links) and no background auto-gc
export GIT_CONFIG_COUNT=2
export GIT_CONFIG_KEY_0=http.version GIT_CONFIG_VALUE_0=HTTP/1.1
export GIT_CONFIG_KEY_1=gc.auto      GIT_CONFIG_VALUE_1=0

log()  { echo -e "\n\033[1;34m==> $*\033[0m"; }
skip() { echo "    [skip] $*"; }

# Submodules SITL never builds. NuttX is also the one that breaks the build
# from a shallow checkout: px_update_git_header.py reads NuttX's version from
# its git tags whenever platforms/nuttx/NuttX/nuttx is checked out.
SKIP_SUBMODULES=(
    platforms/nuttx/NuttX/nuttx
    platforms/nuttx/NuttX/apps
    Tools/simulation/gazebo-classic/sitl_gazebo-classic
    Tools/simulation/jmavsim/jMAVSim
    Tools/simulation/flightgear/flightgear_bridge
    Tools/simulation/jsbsim/jsbsim_bridge
    boards/modalai/voxl2/libfc-sensor-api
)

retry() {
    local n=0
    until "$@"; do
        n=$((n + 1))
        if (( n >= 5 )); then
            echo "    [fail] after 5 attempts: $*" >&2
            return 1
        fi
        echo "    [retry ${n}/5] $*" >&2
        sleep $((n * 10))
    done
}

github_repo() {   # https://github.com/Owner/Repo(.git) -> Owner/Repo
    local u="${1%.git}"
    [[ "${u}" == https://github.com/* ]] || { echo "not a GitHub URL: $1" >&2; return 1; }
    echo "${u#https://github.com/}"
}

# Download github <repo> at <sha> as a tarball and unpack it into <dir>
extract_tarball() {
    local dir=$1 repo=$2 sha=$3 tgz
    tgz=$(mktemp --suffix=.tar.gz)
    retry curl -fsSL --retry 3 --retry-all-errors -o "${tgz}" \
        "https://codeload.github.com/${repo}/tar.gz/${sha}"
    tar xzf "${tgz}" -C "${dir}" --strip-components=1
    rm -f "${tgz}"
}

# Tarballs differ from the commit where .gitattributes uses export-subst /
# export-ignore (libtomcrypt, libtommath). Check out just those files from git;
# the promisor remote fetches the few blobs needed.
restore_exact() {
    local dir=$1
    if [[ -n "$(git -C "${dir}" status --porcelain --untracked-files=no --ignore-submodules=all)" ]]; then
        echo "          tarball differs from commit (export-subst/ignore), restoring from git"
        retry git -C "${dir}" checkout -q -- .
    fi
}

# Blobs git reads from the object store rather than the work tree:
# .gitmodules/.gitattributes (submodule and attribute lookups) and symlinks
# (compared via their blob). Fetch them now, with retries, instead of lazily
# in the middle of `make` over a flaky link.
all_present() {
    local dir=$1; shift
    printf '%s\n' "$@" | git -C "${dir}" cat-file --batch-check | { ! grep -q ' missing$'; }
}
prefetch_blobs() {
    local dir=$1 oids=()
    mapfile -t oids < <(git -C "${dir}" ls-tree -r HEAD | awk '$1=="120000"{print $3}'
                        git -C "${dir}" ls-tree HEAD .gitmodules .gitattributes | awk '{print $3}')
    (( ${#oids[@]} )) || return 0
    retry all_present "${dir}" "${oids[@]}"
}

# Make <dir> a git repo at <sha> with the full file tree, then recurse into
# its own submodules. A marker in .git records a completed fetch.
fetch_repo() {
    local dir=$1 url=$2 sha=$3 repo marker
    marker="${dir}/.git/setup_px4_fetched"
    if [[ -f "${marker}" ]] && [[ "$(git -C "${dir}" rev-parse HEAD)" == "${sha}" ]]; then
        skip "${dir#${PX4_DIR}/} @ ${sha:0:10}"
    else
        local t0=${SECONDS}
        echo "    fetch ${dir#${PX4_DIR}/} @ ${sha:0:10}"
        repo=$(github_repo "${url}")
        rm -rf "${dir}"
        mkdir -p "${dir}"
        git -C "${dir}" init -q
        git -C "${dir}" remote add origin "${url}"
        # Partial-clone remote, so --filter is accepted and missing blobs
        # are fetched on demand if git ever needs one
        git -C "${dir}" config remote.origin.promisor true
        git -C "${dir}" config remote.origin.partialclonefilter blob:none
        extract_tarball "${dir}" "${repo}" "${sha}"
        retry git -C "${dir}" fetch -q --depth 1 --filter=blob:none origin "${sha}"
        git -C "${dir}" reset -q "${sha}"   # HEAD + index to sha; work tree is the tarball
        restore_exact "${dir}"
        touch "${marker}"
        echo "          done in $((SECONDS - t0))s"
    fi
    prefetch_blobs "${dir}"
    fetch_submodules "${dir}"
}

# Fetch the submodules of the repo at <dir> (paths relative to it)
fetch_submodules() {
    local dir=$1 rel line path sha name url
    [[ -s "${dir}/.gitmodules" ]] || return 0
    while read -r line; do
        name=${line%% *}; name=${name#submodule.}; name=${name%.path}
        path=${line#* }
        rel="${dir#${PX4_DIR}}/${path}"; rel=${rel#/}
        if [[ " ${SKIP_SUBMODULES[*]} " == *" ${rel} "* ]]; then
            continue
        fi
        sha=$(git -C "${dir}" ls-tree HEAD "${path}" | awk '$2=="commit"{print $3}')
        [[ -n "${sha}" ]] || { echo "    [warn] no gitlink for ${rel}, skipping" >&2; continue; }
        url=$(git -C "${dir}" config -f .gitmodules "submodule.${name}.url")
        fetch_repo "${dir}/${path}" "${url}" "${sha}"
    done < <(git -C "${dir}" config -f .gitmodules --get-regexp '\.path$')
    # Register URLs in .git/config so `git submodule status/summary` work offline
    git -C "${dir}" submodule init -q 2>/dev/null || true
}

# -------------------------------------------------------
# 1. Source
# -------------------------------------------------------
log "PX4-Autopilot ${PX4_VERSION} in ${PX4_DIR}"
root_marker="${PX4_DIR}/.git/setup_px4_fetched"
if [[ -f "${root_marker}" ]]; then
    skip "PX4 ${PX4_VERSION} source"
elif [[ -d "${PX4_DIR}/.git" ]] && [[ -z "$(git -C "${PX4_DIR}" config remote.origin.partialclonefilter || true)" ]]; then
    # An ordinary clone not made by this script (ours are blob:none partial
    # clones): leave it alone
    cur=$(git -C "${PX4_DIR}" describe --tags --exact-match 2>/dev/null || echo unknown)
    [[ "${cur}" == "${PX4_VERSION}" ]] || echo "    [warn] ${PX4_DIR} is at '${cur}', expected ${PX4_VERSION}." \
        "Leaving it untouched; px4_msgs may not match." >&2
    skip "existing PX4 checkout"
else
    # Fresh, or an interrupted run of this script: start the root over
    rm -rf "${PX4_DIR}"
    # Metadata only: the real tagged commit, so `git describe` gives the version
    retry git clone -q --depth 1 --filter=blob:none --no-checkout -b "${PX4_VERSION}" \
        "${PX4_URL}" "${PX4_DIR}"
    extract_tarball "${PX4_DIR}" PX4/PX4-Autopilot "${PX4_VERSION}"
    git -C "${PX4_DIR}" reset -q
    restore_exact "${PX4_DIR}"
    touch "${root_marker}"
fi

prefetch_blobs "${PX4_DIR}"

log "PX4 submodules (SITL subset)"
fetch_submodules "${PX4_DIR}"

# Our checkouts are partial clones: when git re-checks a file whose stat data
# changed (inode/ctime change when Docker layers the tree), it reads the
# committed blob for text-attribute files, which means a network fetch per
# file (118 on the first `git describe --dirty`). Compare only mtime + size
# (preserved from the tarball) and keep auto-gc off.
if [[ -n "$(git -C "${PX4_DIR}" config remote.origin.partialclonefilter || true)" ]]; then
    while read -r gitdir; do
        repo_dir=$(dirname "${gitdir}")
        git -C "${repo_dir}" config core.checkStat minimal
        git -C "${repo_dir}" config core.trustctime false
        git -C "${repo_dir}" config gc.auto 0
    done < <(find "${PX4_DIR}" -name .git -not -path "${PX4_DIR}/build/*")
fi

# dds_topics.yaml is patched on purpose in step 3; untracked files inside
# submodules (e.g. the grass_world.sdf link in Tools/simulation/gz) are fine
px4_changes=$(git -C "${PX4_DIR}" status --porcelain --untracked-files=no --ignore-submodules=untracked \
              | grep -v 'src/modules/uxrce_dds_client/dds_topics.yaml' || true)
if [[ -n "${px4_changes}" ]]; then
    echo "    [warn] PX4 tree differs from ${PX4_VERSION}:" >&2
    echo "${px4_changes}" | head -20 >&2
fi
[[ ${FETCH_ONLY} -eq 1 ]] && exit 0

# -------------------------------------------------------
# 2. Toolchain / Python deps
# -------------------------------------------------------
stamp="${PX4_DIR}/.setup_env_ubuntu_done"
if [[ -f "${stamp}" ]]; then
    skip "Tools/setup/ubuntu.sh already ran"
else
    # --no-nuttx: simulation only, no hardware toolchain
    bash "${PX4_DIR}/Tools/setup/ubuntu.sh" --no-nuttx
    touch "${stamp}"
fi

# -------------------------------------------------------
# 3. uORB topics the ROS 2 nodes need that PX4 v1.16 does not send over
#    DDS by default. The list is compiled into the firmware.
#      hover_thrust_estimate: uav_vision_png / uav_rl_guidance only leave
#      TAKE_OFF after receiving it
# -------------------------------------------------------
DDS_EXTRA_PUBLICATIONS=(
    "/fmu/out/hover_thrust_estimate px4_msgs::msg::HoverThrustEstimate"
)
log "PX4 DDS topics"
dds_yaml="${PX4_DIR}/src/modules/uxrce_dds_client/dds_topics.yaml"
for entry in "${DDS_EXTRA_PUBLICATIONS[@]}"; do
    read -r topic type <<< "${entry}"
    if grep -q "topic: ${topic}\$" "${dds_yaml}"; then
        skip "${topic} already published"
        continue
    fi
    awk -v t="${topic}" -v ty="${type}" \
        '{print} /^publications:$/ && !done {print ""; print "  - topic: " t; print "    type: " ty; done=1}' \
        "${dds_yaml}" > "${dds_yaml}.tmp" && mv "${dds_yaml}.tmp" "${dds_yaml}"
    echo "    added ${topic}"
done

# -------------------------------------------------------
# 4. SITL build
# -------------------------------------------------------
log "PX4 SITL build"
px4_bin="${PX4_DIR}/build/px4_sitl_default/bin/px4"
if [[ -x "${px4_bin}" ]] && [[ ! "${dds_yaml}" -nt "${px4_bin}" ]]; then
    skip "SITL already built"
else
    # Submodules are already at their pinned commits; stop the build from
    # trying to fetch skipped ones (NuttX etc.) over git
    GIT_SUBMODULES_ARE_EVIL=1 make -C "${PX4_DIR}" px4_sitl
fi
