#!/bin/bash
# Build the C backgammon engine as a shared library.
set -euo pipefail
cd "$(dirname "$0")"   # allow invocation from any directory

ARCH_FLAGS=""
if [ "${PORTABLE:-0}" != 1 ]; then
    if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
        ARCH_FLAGS="-mcpu=native"
    fi
fi

TMP_SO=".tmp.$$.libbg_engine.so"
trap 'rm -f "$TMP_SO"' EXIT

echo "Building libbg_engine.so ..."
gcc -O3 $ARCH_FLAGS -shared -fPIC -o "$TMP_SO" bg_engine.c -Wall
mv -f "$TMP_SO" libbg_engine.so
echo "Success: libbg_engine.so created."
