#!/bin/bash
# Builds the audio engines (seda, formatter, EMA) into build/audio.mjs and build/audio.wasm. "build-audio.sh test" checks the kernels instead.
# Needs fetch.sh first. Only ggml/ of llama.cpp is used, and nothing in it is changed.
. "$(dirname "$0")/env.sh"
N=$WEB/native
GGML=$TOOLS/llama.cpp/ggml
B=$TOOLS/audio
FLAGS="-O3 -msimd128 -mrelaxed-simd -pthread -DNDEBUG $MAP"
mkdir -p "$B" "$WEB/build"
cd "$B"
[ -f "$B/ggml/Makefile" ] || emcmake cmake -S "$N" -DGGML="$GGML" -B "$B/ggml" -DCMAKE_BUILD_TYPE=Release -DEMSCRIPTEN_SYSTEM_PROCESSOR=wasm \
  -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF -DGGML_WEBGPU=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
  -DCMAKE_C_FLAGS="$FLAGS" -DCMAKE_CXX_FLAGS="$FLAGS"
emmake make -C "$B/ggml" ggml ggml-cpu -j"$JOBS"
LIBS=$(find "$B/ggml" -name 'libggml*.a' | sort -r)
CPP="$FLAGS -ffast-math -fno-finite-math-only -std=c++17 -I$N -I$GGML/include -D_fseeki64=fseeko -D__declspec(x)=__attribute__((used))"
if [ "$1" = test ]; then
  em++ $CPP "$N/test_kernels.cpp" $LIBS -o "$B/test.js" -sINITIAL_MEMORY=64MB -sEXIT_RUNTIME=1
  exec node "$B/test.js"
fi
em++ $CPP -c "$N/seda.cpp" -o "$B/seda.o"
em++ $CPP -DSHIM_NARROW -c "$N/ema.cpp" -o "$B/ema.o"
em++ $CPP -c "$N/formatter.cpp" -o "$B/formatter.o"
em++ $CPP -c "$N/ggml_glue.cpp" -o "$B/ggml_glue.o"
API=$(cat "$N"/{seda,ema,formatter}.cpp | grep -oE '^API [^(]*[ *]([a-z_]+)\(' | grep -oE '[a-z_]+\($' | tr -d '(' | sed 's/^/_/' | paste -sd,)
em++ $FLAGS "$B"/{seda,ema,formatter,ggml_glue}.o $LIBS -Wl,--wrap,ggml_graph_plan -Wl,--wrap,quantize_row_q8_0 -o "$WEB/build/audio.mjs" \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node -sINITIAL_MEMORY=64MB -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=2GB \
  -sSTACK_SIZE=2MB -sDEFAULT_PTHREAD_STACK_SIZE=1MB -sPTHREAD_POOL_SIZE='Module["threads"]||4' \
  -sEXPORTED_FUNCTIONS=$API,_audio_pool,_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=ccall,FS,NODEFS,WORKERFS,HEAPU8,HEAPF32,HEAP32,UTF8ToString,wasmMemory \
  -lnodefs.js -lworkerfs.js -Wno-pthreads-mem-growth
ls -l "$WEB/build"
