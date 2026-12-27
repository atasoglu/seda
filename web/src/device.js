// Can this browser run the assistant? Returns null, or the first thing that is missing.
// Codes: webgpu (none), gpu (too little or only emulated), jspi, simd, isolation, storage, microphone, memory, space. Phones are not refused as such, only for what they lack.
const LARGEST_TENSOR = 330301440;                                                         // Gemma's token embeddings, bytes
const RELAXED_SIMD = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 15, 1, 13, 0, 65, 1, 253, 15, 65, 2, 253, 15, 253, 128, 2, 11]);
export async function missingOnThisDevice(store) {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" }).catch(() => null); if (!adapter) return "webgpu";
  const emulated = adapter.isFallbackAdapter || adapter.info?.isFallbackAdapter || /swiftshader|llvmpipe|basic render/i.test(`${adapter.info?.architecture} ${adapter.info?.device} ${adapter.info?.description}`);
  if (emulated || !adapter.features.has("shader-f16") || adapter.limits.maxStorageBufferBindingSize < LARGEST_TENSOR || adapter.limits.maxBufferSize < LARGEST_TENSOR) return "gpu";   // what ggml's WebGPU backend needs; browsers do not tell the size of the graphics memory
  if (!("Suspending" in WebAssembly)) return "jspi";                                       // lets WebAssembly wait for the GPU
  if (!WebAssembly.validate(RELAXED_SIMD)) return "simd";
  if (!crossOriginIsolated) return "isolation";                                            // needed for threads
  try { await navigator.storage.getDirectory(); } catch { return "storage"; }                 // missing, or refused as in some private windows
  if (!navigator.mediaDevices?.getUserMedia) return "microphone";
  if (navigator.deviceMemory <= 4) return "memory";                                        // the page needs about 3 GB
  try { new WebAssembly.Memory({ initial: 256, maximum: 65536, shared: true }); } catch { return "memory"; }   // the 4 GB address range that the language model reserves
  if (store) { const { have, total } = await store.status(), { quota = Infinity, usage = 0 } = await navigator.storage.estimate(); if (quota - usage < total - have) return "space"; }
  return null;
}
