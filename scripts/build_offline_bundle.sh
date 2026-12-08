#!/usr/bin/env bash
# Build an offline install bundle of rnsbursts for a linux-64 workstation with no network.
#
# Run on a CONNECTED linux-64 machine that has conda (or mamba) plus conda-lock and conda-pack:
#     conda install -n base -c conda-forge conda-lock conda-pack
#     scripts/build_offline_bundle.sh [OUT_DIR]          # default OUT_DIR: dist/
#
# Steps:
#   1. conda-lock: solve environment.yml for linux-64 -> environment.lock.yml (conda-lock unified
#      lock, conda + pip packages; commit this file), then render conda-linux-64.lock from it
#      (@EXPLICIT format, conda packages only, for `conda create --file`).
#   2. Create a throw-away environment from the lock, install rnsbursts into it (no deps: the lock
#      already holds them), check that the CLI and R packages load.
#   3. conda-pack: pack that environment into OUT_DIR/rnsbursts-env-linux-64.tar.gz.
#   4. Copy the lock, the rnsbursts wheel, requirements.lock.txt and r-packages.txt next to it,
#      and write OUT_DIR/INSTALL_OFFLINE.txt and SHA256SUMS.
#
# On the workstation (no network), see README "Install, offline":
#     mkdir -p ~/envs/rnsbursts && tar -xzf rnsbursts-env-linux-64.tar.gz -C ~/envs/rnsbursts
#     source ~/envs/rnsbursts/bin/activate && conda-unpack
#     rnsbursts --version
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$REPO/dist}"
PLATFORM="linux-64"
ENV_NAME="rnsbursts-bundle-$$"
LOCK="$REPO/environment.lock.yml"
EXPLICIT="$REPO/conda-$PLATFORM.lock"
PACK="$OUT/rnsbursts-env-$PLATFORM.tar.gz"

die() { echo "build_offline_bundle: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "'$1' not found on PATH ($2)"; }

need conda "install Miniforge or Miniconda"
need conda-lock "conda install -n base -c conda-forge conda-lock"
need conda-pack "conda install -n base -c conda-forge conda-pack"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || die "run on linux x86_64 (conda-pack archives are not cross-platform)"

VERSION="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$REPO/src/rnsbursts/_version.py")"
[ -n "$VERSION" ] || die "cannot read the version from src/rnsbursts/_version.py"
mkdir -p "$OUT"

cleanup() { conda env remove -y -n "$ENV_NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "== 1/4 lock environment.yml for $PLATFORM -> $LOCK"
conda-lock lock --file "$REPO/environment.yml" --platform "$PLATFORM" --lockfile "$LOCK"
(cd "$REPO" && conda-lock render --kind explicit --platform "$PLATFORM" \
    --filename-template "conda-{platform}.lock" "$LOCK")
[ -f "$EXPLICIT" ] || die "explicit lock $EXPLICIT not rendered"
grep -q '^@EXPLICIT' "$EXPLICIT" || die "$EXPLICIT is not an @EXPLICIT lock"

echo "== 2/4 create $ENV_NAME from the lock and install rnsbursts $VERSION"
conda-lock install --name "$ENV_NAME" "$LOCK"
conda run -n "$ENV_NAME" python -m pip wheel --no-deps -w "$OUT" "$REPO"
shopt -s nullglob
WHEELS=("$OUT"/rnsbursts-"$VERSION"-*.whl)
shopt -u nullglob
[ "${#WHEELS[@]}" -ge 1 ] || die "wheel not built (no $OUT/rnsbursts-$VERSION-*.whl)"
WHEEL="${WHEELS[0]}"
conda run -n "$ENV_NAME" python -m pip install --no-deps --no-index "$WHEEL"
conda run -n "$ENV_NAME" rnsbursts --version
conda run -n "$ENV_NAME" Rscript -e 'for (p in c("glmmTMB", "DHARMa", "jsonlite")) cat(p, as.character(packageVersion(p)), "\n")'

echo "== 3/4 conda-pack -> $PACK"
rm -f "$PACK"
conda-pack -n "$ENV_NAME" -o "$PACK"

echo "== 4/4 bundle files"
cp "$LOCK" "$EXPLICIT" "$REPO/requirements.lock.txt" "$REPO/r-packages.txt" "$OUT/"
cat > "$OUT/INSTALL_OFFLINE.txt" <<EOF
rnsbursts $VERSION offline bundle ($PLATFORM), built $(date -u +%Y-%m-%dT%H:%M:%SZ)

  sha256sum -c SHA256SUMS
  mkdir -p ~/envs/rnsbursts
  tar -xzf $(basename "$PACK") -C ~/envs/rnsbursts
  source ~/envs/rnsbursts/bin/activate
  conda-unpack
  rnsbursts --version
  Rscript -e 'library(glmmTMB); library(DHARMa); library(jsonlite)'

No network access is needed after copying this folder to the workstation.
EOF
(cd "$OUT" && sha256sum "$(basename "$PACK")" "$(basename "$WHEEL")" environment.lock.yml \
    "$(basename "$EXPLICIT")" \
    requirements.lock.txt r-packages.txt > SHA256SUMS)
echo "done: $OUT"
