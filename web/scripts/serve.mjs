// Local server for the example and the page: node scripts/serve.mjs [port]. Only on 127.0.0.1.
// Sends the two isolation headers that threads need. MODELS=folder serves the model files from the disk instead of the Hub.
import http from "node:http";
import { createReadStream, statSync } from "node:fs";
import { extname, join, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";

const root = resolve(import.meta.dirname, ".."), space = join(root, "space");
const models = process.env.MODELS && resolve(process.env.MODELS);
const types = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm", ".woff2": "font/woff2" };
const headers = { "Cache-Control": "no-cache", "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" };

// [folder, path in it] of a URL: / is the page, /seda-live/ the library, /example/ the example, /models/ the models
function locate(path) {
  const [, first, ...rest] = path.split("/");
  if (first === "seda-live") return [root, rest.join("/")];
  if (first === "example") return [join(root, "example"), rest.join("/") || "index.html"];
  if (first === "models" && models) return [models, rest.join("/")];
  return [space, path.slice(1) || "index.html"];
}

export const serve = (port) => new Promise((ready) => {
  const server = http.createServer((request, response) => {
    const path = decodeURIComponent(new URL(request.url, "http://x").pathname);
    if (path === "/config.js" && models) {
      response.writeHead(200, { ...headers, "Content-Type": types[".js"] });
      return response.end('export const MODELS_URL = "/models/", MODELS_VERSION = "v1";');
    }
    const [folder, name] = locate(path), file = resolve(folder, name);
    let size;
    try {
      const stat = statSync(file);
      if (!file.startsWith(folder + sep) || !stat.isFile()) throw Error();
      size = stat.size;
    } catch {
      response.writeHead(404, headers);
      return response.end();
    }
    const range = /^bytes=(\d+)-(\d*)$/.exec(request.headers.range ?? "");
    const start = range ? +range[1] : 0, end = range?.[2] ? Math.min(+range[2], size - 1) : size - 1;
    if (range && start >= size) {
      response.writeHead(416, { ...headers, "Content-Range": `bytes */${size}` });
      return response.end();
    }
    response.writeHead(range ? 206 : 200, {
      ...headers, "Content-Type": types[extname(file)] ?? "application/octet-stream", "Content-Length": end - start + 1, "Accept-Ranges": "bytes",
      ...(range ? { "Content-Range": `bytes ${start}-${end}/${size}` } : {}),
    });
    if (request.method === "HEAD" || !size) return response.end();
    createReadStream(file, { start, end }).on("error", () => response.destroy()).pipe(response);
  });
  server.listen(port, "127.0.0.1", () => ready(server));
});

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const port = +(process.argv[2] ?? 8125);
  await serve(port);
  console.log(`page: http://127.0.0.1:${port}/  example: http://127.0.0.1:${port}/example/`);
}
