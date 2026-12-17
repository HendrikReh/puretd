#!/usr/bin/env bash
# Build the selection executable in a fresh pinned source tree.
set -euo pipefail
umask 077
cd "$(git rev-parse --show-toplevel)"
dojo=${1:?Pass the NeonDojo repository}
out=${2:?Pass a new ignored output directory}
mkdir -p "$(dirname "$out")"
mkdir "$out"
out="$(cd "$out" && pwd)"
pin() {
  PYTHONPATH=tools python3 -B -c 'import suite_contact as c,sys; print(c.PLAN["revisions"][sys.argv[1]])' "$1"
}
mkdir "$out/neondojo" "$out/puretd"
git -C "$dojo" archive -o "$out/neondojo.tar" "$(pin neondojo)" Cargo.toml Cargo.lock backend crates tools/puretd
git archive -o "$out/puretd.tar" "$(pin neondojo_puretd_build)" rust c_api c_engine c_inference LICENSE
tar -xf "$out/neondojo.tar" -C "$out/neondojo"
tar -xf "$out/puretd.tar" -C "$out/puretd"
cp tools/suite_contact_validate.rs "$out/neondojo/crates/neongammon-engine/examples/"
export CARGO_TARGET_DIR="$out/target"
cargo build --locked --release -j 2 --manifest-path "$out/neondojo/Cargo.toml" \
  -p neongammon-engine --example suite_contact_validate
cp "$CARGO_TARGET_DIR/release/examples/suite_contact_validate" "$out/"
(cd "$out" && shasum -a 256 suite_contact_validate > build.sha256)
