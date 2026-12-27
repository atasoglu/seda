# Versions and folders for the build scripts. TOOLS is where compilers and sources are kept (about 3 GB).
set -e
WEB=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TOOLS=${TOOLS:-$HOME/.cache/seda-live-build}
export EM_CONFIG=$TOOLS/em_config
# Windows programs on the WSL path confuse CMake
export PATH=$TOOLS/node/bin:$TOOLS/emsdk/install/emscripten:$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/' | paste -sd:)
# No folder names of this computer in the binaries
MAP="-ffile-prefix-map=$TOOLS/= -ffile-prefix-map=$WEB/="
JOBS=${JOBS:-$(nproc)}
