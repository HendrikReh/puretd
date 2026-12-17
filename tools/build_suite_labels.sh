#!/usr/bin/env bash
# Build the two command-line helpers without editing either engine checkout.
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
dojo_rev="$(pin neondojo)"
pure_rev="$(pin neondojo_puretd_build)"
mkdir "$out/neondojo" "$out/puretd"
git -C "$dojo" archive "$dojo_rev" Cargo.toml Cargo.lock backend crates tools/neongammon tools/puretd | tar -xf - -C "$out/neondojo"
git archive "$pure_rev" rust c_api c_engine c_inference LICENSE | tar -xf - -C "$out/puretd"
src="$out/neondojo/crates/neongammon-engine/examples"
cp tools/suite_contact_review.rs "$src/"
export CARGO_TARGET_DIR="$out/target"
cargo build --locked --release --manifest-path "$out/neondojo/Cargo.toml" -p neongammon-engine \
  --example stage12_lab --example suite_contact_review
for name in stage12_lab suite_contact_review; do
  cp "$CARGO_TARGET_DIR/release/examples/$name" "$out/"
done
cp "$out/neondojo/tools/neongammon/"{gnubg_stage12,stage124_expert}.py "$out/"
(
  cd "$out"
  shasum -a 256 stage12_lab suite_contact_review gnubg_stage12.py stage124_expert.py > build.sha256
  shasum -a 256 -c build.sha256
)
