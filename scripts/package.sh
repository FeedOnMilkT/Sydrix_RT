#!/usr/bin/env bash
# Builds the prebuilt package for a release (scripts/dev package): the program, its GPU kernels,
# the license and the agent's configuration, as build/dist/sydrix-<version>-macos-arm64.tar.gz.
# The program finds sydrix.metallib next to itself, so the folder can be anywhere.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

version="$(cargo metadata --no-deps --format-version 1 |
  python3 -c 'import json,sys; print(next(p["version"] for p in json.load(sys.stdin)["packages"] if p["name"] == "sydrix-cli"))')"
name="sydrix-$version-macos-arm64"
dist="$ROOT/build/dist"
target="$ROOT/build/package"

# A build directory of its own: the flags keep the paths of this machine out of the program, and
# would make every other build start from scratch.
cargo_home="${CARGO_HOME:-$HOME/.cargo}"
export RUSTFLAGS="--remap-path-prefix=$ROOT=. --remap-path-prefix=$cargo_home=cargo --remap-path-prefix=$HOME=~"
export CXXFLAGS="-ffile-prefix-map=$ROOT=." CFLAGS="-ffile-prefix-map=$ROOT=."
export SYDRIX_DEFAULT_METALLIB=""
export CARGO_PROFILE_RELEASE_STRIP="symbols"
cargo build --release -p sydrix-cli --target-dir "$target"

program="$target/release/sydrix"
metallib="$(find "$target/release/build" -path '*/build/engine/sydrix.metallib' -print0 |
  xargs -0 ls -t | head -1)"
if [[ -z "$metallib" ]]; then
  echo "no sydrix.metallib: is the Metal Toolchain installed?" >&2
  exit 1
fi
if strings -a "$program" "$metallib" | grep -F "$HOME" >&2; then
  echo "the package would contain paths of this machine (above)" >&2
  exit 1
fi

rm -rf "${dist:?}/$name" "$dist/$name.tar.gz" "$dist/$name.tar.gz.sha256"
mkdir -p "$dist/$name"
cp "$program" "$metallib" LICENSE "$dist/$name/"
python3 scripts/third_party_licenses.py >"$dist/$name/THIRD_PARTY_LICENSES.txt"
cp scripts/package-readme.md "$dist/$name/README.md"
cp -R configs/pi "$dist/$name/pi"
codesign --verify "$dist/$name/sydrix"
tar -C "$dist" --no-xattrs --uid 0 --gid 0 --uname '' --gname '' -czf "$dist/$name.tar.gz" "$name"
(cd "$dist" && shasum -a 256 "$name.tar.gz" >"$name.tar.gz.sha256")
echo "$dist/$name.tar.gz"
