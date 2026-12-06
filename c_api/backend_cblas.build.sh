# Sourced by build.sh. CBLAS backend (cblas_sgemm/sgemv):
#   - macOS (Darwin): Apple Accelerate framework (AMX/SME, single-threaded via BLASSetThreading)
#   - Linux/other: LP64 OpenBLAS ($OPENBLAS_DIR, pkg-config openblas, or ldconfig)
# numpy's bundled OpenBLAS (ILP64, scipy_openblas64_ symbols) is never used.
BACKEND_SRC=backend_cblas.c
BACKEND_CC=gcc
BACKEND_LINKER=gcc
BACKEND_CFLAGS=""
if [ "$(uname -s)" = "Darwin" ]; then
    BACKEND_CFLAGS="-DACCELERATE_NEW_LAPACK -DBGBOT_APPLE_ACCELERATE"
    BACKEND_LDFLAGS="-framework Accelerate -lpthread"
    echo "[cblas] Apple Accelerate: $BACKEND_LDFLAGS"
elif [ -n "${OPENBLAS_DIR:-}" ]; then
    if [ ! -e "$OPENBLAS_DIR/lib/libopenblas.so" ]; then
        echo "[cblas] OPENBLAS_DIR=$OPENBLAS_DIR has no lib/libopenblas.so" >&2
        return 1
    fi
    BACKEND_LDFLAGS="-L$OPENBLAS_DIR/lib -lopenblas -Wl,-rpath,$OPENBLAS_DIR/lib -lpthread"
    echo "[cblas] OpenBLAS: $BACKEND_LDFLAGS"
elif pkg-config --exists openblas 2>/dev/null; then
    _ob_libdir=$(pkg-config --variable=libdir openblas)
    BACKEND_LDFLAGS="$(pkg-config --libs openblas) -Wl,-rpath,$_ob_libdir -lpthread"
    echo "[cblas] OpenBLAS: $BACKEND_LDFLAGS"
elif _ob_so=$(ldconfig -p 2>/dev/null | grep -o '/[^ ]*/libopenblas[^ /]*\.so[.0-9]*$' | grep -v 64_ | head -1) \
        && [ -n "$_ob_so" ]; then
    BACKEND_LDFLAGS="$_ob_so -Wl,-rpath,$(dirname "$_ob_so") -lpthread"
    echo "[cblas] OpenBLAS: $BACKEND_LDFLAGS"
else
    return 1
fi
