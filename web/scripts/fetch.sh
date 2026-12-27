#!/bin/bash
# Downloads Emscripten 4.0.20, Node, llama.cpp and Dawn's WebGPU bindings into TOOLS, checks them and unpacks them. Nothing is installed.
. "$(dirname "$0")/env.sh"
D=$TOOLS/downloads
mkdir -p "$D"
get() {
  [ -f "$D/$1" ] || curl -sSfL -o "$D/$1" "$3"
  echo "$2  $D/$1" | sha256sum -c --quiet
}
E_URL=https://storage.googleapis.com/webassembly/emscripten-releases-builds
get emscripten.tar.xz a06e7ddda0c168f7ad52e6e0509c98db3545dcb254d3b9052e9e6b8423eaee7d $E_URL/linux/c387d7a7e9537d0041d2c3ae71b7538cc978104e/wasm-binaries.tar.xz
get node.tar.xz f4cb75bb036f0d0eddf6b79d9596df1aaab9ddccd6a20bf489be5abe9467e84e $E_URL/deps/node-v22.16.0-linux-x64.tar.xz
get llama.tar.gz e5dba5c3333fcb8cf34e0f2412b71e1995c8ce00c380826edd31f2e0b10ea83a https://codeload.github.com/ggml-org/llama.cpp/tar.gz/08c00f2becc85024ef5cb4d705e402bf9a65b0a0
get emdawn.zip 8dcae86c630d76b6794b271c6572becba36f4237d132bee121a56638c3d76575 https://github.com/google/dawn/releases/download/v20260317.182325/emdawnwebgpu_pkg-v20260317.182325.zip

[ -d "$TOOLS/emsdk/install" ] || { mkdir -p "$TOOLS/emsdk"; tar xJf "$D/emscripten.tar.xz" -C "$TOOLS/emsdk"; }
[ -d "$TOOLS/node/bin" ] || { mkdir -p "$TOOLS/node"; tar xJf "$D/node.tar.xz" -C "$TOOLS/node" --strip-components=1; }
cat > "$EM_CONFIG" <<C
LLVM_ROOT='$TOOLS/emsdk/install/bin'
BINARYEN_ROOT='$TOOLS/emsdk/install'
NODE_JS='$TOOLS/node/bin/node'
C
if [ ! -d "$TOOLS/llama.cpp" ]; then
  mkdir -p "$TOOLS/llama.tmp"
  tar xzf "$D/llama.tar.gz" -C "$TOOLS/llama.tmp" --strip-components=1
  cd "$TOOLS/llama.tmp"
  # wllama's build asks git for a version
  git init -q
  git add -A
  git -c user.name=build -c user.email=build@localhost commit -qm "llama.cpp 08c00f2"
  git apply "$WEB/native/wllama-llama.cpp.patch"
  git -c user.name=build -c user.email=build@localhost commit -qam "wllama-llama.cpp.patch"
  mv "$TOOLS/llama.tmp" "$TOOLS/llama.cpp"
fi
[ -d "$TOOLS/emdawn" ] || python3 -m zipfile -e "$D/emdawn.zip" "$TOOLS/emdawn"
echo "ready: $TOOLS"
