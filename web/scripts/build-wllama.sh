#!/bin/bash
# Builds wllama's module with the patched llama.cpp into build/wllama.wasm. Needs fetch.sh and "npm install" first.
. "$(dirname "$0")/env.sh"
WLLAMA=${WLLAMA:-$WEB/node_modules/@wllama/wllama}
W=$TOOLS/wllama
mkdir -p "$W/build" "$W/src/wasm" "$WEB/build"
cp -r "$WLLAMA"/{cpp,scripts,src,CMakeLists.txt,package.json} "$W/"
ln -sfn "$TOOLS/llama.cpp" "$W/llama.cpp"
cd "$W/build"
[ -f Makefile ] || CFLAGS=$MAP CXXFLAGS=$MAP emcmake cmake .. -DEMSCRIPTEN_SYSTEM_PROCESSOR=wasm -DLLAMA_WASM_MEM64=OFF -DGGML_RPC=ON \
  -DGGML_WEBGPU=ON -DGGML_WEBGPU_JSPI=ON -DEMDAWNWEBGPU_DIR="$TOOLS/emdawn/emdawnwebgpu_pkg" -DWLLAMA_TEST_BACKEND=OFF
emmake make wllama -j"$JOBS"
cd ..
node scripts/pack_wasm.js build/wllama.wasm src/wasm/wllama.wasm
cp src/wasm/wllama.wasm "$WEB/build/wllama.wasm"
ls -l "$WEB/build"
