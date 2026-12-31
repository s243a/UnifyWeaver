#!/usr/bin/env bash
set -euo pipefail

PPA="ppa:swi-prolog/stable"
SWI_PKG="${SWI_PROLOG_PKG:-swi-prolog-nox}"

log() {
  echo "INFO: $*" >&2
}

warn() {
  echo "WARN: $*" >&2
}

error() {
  echo "ERROR: $*" >&2
}

retry() {
  local attempts="$1"
  local delay_seconds="$2"
  shift 2

  local attempt=1
  while true; do
    local exit_code
    if "$@"; then
      return 0
    else
      exit_code=$?
    fi

    if [ "$attempt" -ge "$attempts" ]; then
      return "$exit_code"
    fi

    warn "command failed (attempt ${attempt}/${attempts}, exit=${exit_code}): $*"
    sleep "$delay_seconds"
    attempt=$((attempt + 1))
    delay_seconds=$((delay_seconds * 2))
  done
}

print_runner_diagnostics() {
  if [ -f /etc/os-release ]; then
    log "Runner OS metadata:"
    sed 's/^/  /' /etc/os-release || true
  fi
}

print_swi_diagnostics() {
  if command -v swipl >/dev/null 2>&1; then
    log "SWI-Prolog version:"
    swipl --version || true
  else
    warn "swipl is not on PATH after installation."
  fi

  if command -v apt-cache >/dev/null 2>&1; then
    log "apt-cache policy ${SWI_PKG}:"
    apt-cache policy "${SWI_PKG}" | sed 's/^/  /' || true
  fi

  if command -v dpkg-query >/dev/null 2>&1; then
    log "Installed SWI-Prolog package version:"
    dpkg-query -W -f='  ${Package}: ${Version}\n' "${SWI_PKG}" swi-prolog 2>/dev/null || true
  fi
}

install_swi_pkg() {
  if retry 3 5 sudo apt-get install -y --no-install-recommends "${SWI_PKG}"; then
    return 0
  fi
  if [ "${SWI_PKG}" != "swi-prolog" ]; then
    warn "Package ${SWI_PKG} unavailable; falling back to swi-prolog."
    SWI_PKG="swi-prolog"
    retry 3 5 sudo apt-get install -y --no-install-recommends swi-prolog
    return $?
  fi
  return 1
}

remove_ppa_and_refresh() {
  warn "Removing ${PPA} and refreshing apt indexes..."
  timeout 90 sudo apt-add-repository --no-update --remove "$PPA" -y || true
  # Drop any explicit noble fallback list left from a previous attempt.
  sudo rm -f /etc/apt/sources.list.d/swi-prolog-noble-fallback.list || true
  retry 3 5 sudo apt-get update -qq
}

ppa_source_present() {
  find /etc/apt/sources.list /etc/apt/sources.list.d \
    -type f \( -name '*.list' -o -name '*.sources' \) \
    -exec grep -q 'ppa.launchpadcontent.net/swi-prolog/stable' {} + 2>/dev/null
}

universe_enabled() {
  find /etc/apt/sources.list /etc/apt/sources.list.d \
    -type f \( -name '*.list' -o -name '*.sources' \) \
    -exec grep -Eq '(^[^#]*\buniverse\b|^Components:.*\buniverse\b)' {} + 2>/dev/null
}

# swi-prolog lives in universe on Ubuntu (including 26.04 resolute). GitHub's
# ubuntu-latest images sometimes omit or partially sync that component.
ensure_universe_enabled() {
  if universe_enabled; then
    return 0
  fi
  warn "Enabling apt 'universe' (needed for distro swi-prolog)..."
  if command -v apt-add-repository >/dev/null 2>&1; then
    timeout 90 sudo apt-add-repository --no-update -y universe || true
  fi
}

# Last-resort: pin the PPA's noble (24.04) suite when the current codename's
# PPA index is empty/partial (seen intermittently on resolute runners).
install_from_noble_ppa_fallback() {
  warn "Falling back to noble suite packages from ${PPA}..."
  local list=/etc/apt/sources.list.d/swi-prolog-noble-fallback.list
  echo "deb https://ppa.launchpadcontent.net/swi-prolog/stable/ubuntu noble main" | \
    sudo tee "$list" >/dev/null
  # Signing key should already be present if we added the PPA earlier; if not,
  # re-add the PPA briefly so apt-key/signed-by lands, then keep the noble list.
  if ! ppa_source_present; then
    timeout 120 sudo apt-add-repository --no-update "$PPA" -y || true
  fi
  retry 3 5 sudo apt-get update -qq
  install_swi_pkg
}

print_runner_diagnostics

if ! command -v apt-add-repository >/dev/null 2>&1; then
  retry 3 5 sudo apt-get update -qq
  retry 3 5 sudo apt-get install -y --no-install-recommends software-properties-common
fi

ensure_universe_enabled

added=0
if retry 3 5 timeout 120 sudo apt-add-repository --no-update "$PPA" -y; then
  added=1
  log "Added ${PPA}."
else
  warn "Could not add ${PPA}; installing SWI-Prolog from default Ubuntu repo."
  if ppa_source_present; then
    warn "${PPA} appears to be partially configured; removing it before fallback."
    remove_ppa_and_refresh
  fi
fi

if ! retry 3 5 sudo apt-get update -qq; then
  if [ "$added" -eq 1 ]; then
    warn "apt-get update failed after adding ${PPA}; falling back to default Ubuntu repo."
    remove_ppa_and_refresh
    added=0
  else
    error "apt-get update failed before SWI-Prolog installation."
    exit 1
  fi
fi

if ! install_swi_pkg; then
  if [ "$added" -eq 1 ]; then
    warn "SWI-Prolog install failed with ${PPA}; retrying from default Ubuntu repo."
    remove_ppa_and_refresh
    added=0
    if ! install_swi_pkg; then
      warn "Default-repo install failed; trying noble PPA suite fallback."
      install_from_noble_ppa_fallback
    fi
  else
    warn "Default-repo install failed; trying noble PPA suite fallback."
    if ! install_from_noble_ppa_fallback; then
      error "Failed to install swi-prolog from default Ubuntu repo and noble fallback."
      exit 1
    fi
  fi
fi

if ! command -v swipl >/dev/null 2>&1; then
  error "swi-prolog install completed but swipl is not available on PATH."
  exit 1
fi

print_swi_diagnostics
