// Writes downloads in place, so that a stopped download keeps its bytes. Only Workers have synchronous file access.
const stop = new AbortController(), fail = (code, text) => Object.assign(Error(text), { code });
onmessage = async ({ data }) => {
  if (data === "stop") return stop.abort();
  try {
    let dir = await navigator.storage.getDirectory(); for (const p of data.path) dir = await dir.getDirectoryHandle(p, { create: true });
    let have = Object.values(data.have).reduce((a, b) => a + b, 0), shown = 0; const report = (n, force) => { have += n; const t = performance.now(); if (force || t - shown > 100) { shown = t; postMessage({ have }); } }; report(0, true);
    for (const f of data.files) {
      const out = await (await dir.getFileHandle(f.file, { create: true })).createSyncAccessHandle();
      try {
        for (let tries = 0; ; tries++) {
          let at = out.getSize(); if (at > f.bytes) { report(-at); out.truncate(at = 0); } if (at === f.bytes) break;
          try {
            const r = await fetch(f.url, { headers: at ? { Range: `bytes=${at}-` } : {}, signal: stop.signal, cache: "no-store" }); if (!r.ok) throw fail(r.status === 401 || r.status === 403 || r.status === 404 ? "missing" : "network", `${f.name}: HTTP ${r.status}`);
            if (at && r.status !== 206) { report(-at); out.truncate(at = 0); }                     // the server sent the whole file again
            const from = at, body = r.body.getReader(); for (let c; !(c = await body.read()).done;) { if (at + c.value.length > f.bytes) throw fail("missing", `${f.name}: unexpected size`); at += out.write(c.value, { at }); report(c.value.length); }
            out.flush(); if (at > from) tries = 0;
          } catch (e) { out.flush(); if (stop.signal.aborted || e.code === "missing" || e.name === "QuotaExceededError" || tries >= 4) throw e; await new Promise((r) => setTimeout(r, 1000 * 2 ** tries)); }
        }
      } finally { out.close(); }
    }
    report(0, true); postMessage({ done: true });
  } catch (e) { postMessage({ error: String(e.message ?? e), code: e.name === "QuotaExceededError" ? "space" : e.code ?? "network" }); }
};
