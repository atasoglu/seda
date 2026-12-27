// WORKERFS reads the Blobs in place, so the weights are never held twice. Workers only.
export const mountBlobs = (files) => (M) => { M.FS.mkdir("/m"); M.FS.mount(M.WORKERFS, { blobs: Object.entries(files).map(([name, data]) => ({ name, data })) }, "/m"); return "/m"; };
