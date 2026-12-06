# Sourced by build.sh. Hand-written x86-64 SIMD backend: runtime ISA dispatch
# (AVX-512 / AVX2+FMA / scalar), no dependencies.
_arch=$(uname -m)
if [ "$_arch" != "x86_64" ] && [ "$_arch" != "amd64" ]; then
    return 1
fi
BACKEND_SRC=backend_simd.c
BACKEND_CC=gcc
BACKEND_CFLAGS="-std=gnu11"
BACKEND_LDFLAGS=""
BACKEND_LINKER=gcc
