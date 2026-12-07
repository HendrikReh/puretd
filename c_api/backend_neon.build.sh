# Sourced by build.sh. Apple Silicon / AArch64 NEON backend backed by
# rust/puretd-nn (via rust/puretd-capi-neon staticlib).
_arch=$(uname -m)
if [ "${PURETD_FORCE_NEON:-0}" != "1" ] && [ "$_arch" != "arm64" ] && [ "$_arch" != "aarch64" ]; then
    return 1
fi
if ! command -v cargo >/dev/null 2>&1; then
    echo "[neon] cargo not found in PATH" >&2
    return 1
fi
echo "[neon] building rust/puretd-capi-neon (release)"
_rustflags="${RUSTFLAGS:-}"
if [ "${PORTABLE:-0}" != 1 ] && [ "$(uname -s)" = "Darwin" ] && [ "$_arch" = "arm64" ]; then
    case " $_rustflags " in
        *" target-cpu="*) ;;
        *) _rustflags="${_rustflags:+$_rustflags }-C target-cpu=native" ;;
    esac
fi
if ! RUSTFLAGS="$_rustflags" cargo build --release --manifest-path ../rust/Cargo.toml -p puretd-capi-neon; then
    echo "[neon] cargo build failed" >&2
    return 1
fi
_neon_target_dir="${CARGO_TARGET_DIR:-../rust/target}"
_neon_lib="$_neon_target_dir/release/libpuretd_capi_neon.a"
if [ ! -f "$_neon_lib" ]; then
    echo "[neon] missing $_neon_lib after cargo build" >&2
    return 1
fi
BACKEND_SRC=backend_neon.c
BACKEND_CC=gcc
BACKEND_CFLAGS="-std=gnu11"
# The archive path follows CARGO_TARGET_DIR and may contain spaces: it goes
# in the array, so it reaches the linker as one argument.
BACKEND_LINK_ARGS=("$_neon_lib")
BACKEND_LDFLAGS=""
if [ "$(uname -s)" != "Darwin" ]; then
    BACKEND_LDFLAGS="-lpthread -ldl"
fi
BACKEND_LINKER=gcc
