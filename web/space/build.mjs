// Collects everything the page needs into site/, ready to be served as a static Space.
import { cpSync, rmSync } from "node:fs";
import { join } from "node:path";

const here = import.meta.dirname, library = join(here, ".."), site = join(here, "site");
rmSync(site, { recursive: true, force: true });
for (const f of ["index.html", "style.css", "app.js", "orb.js", "config.js", "README.md", "fonts"]) cpSync(join(here, f), join(site, f), { recursive: true });
for (const f of ["src", "vendor", "licenses", "LICENSE", "THIRD_PARTY_NOTICES.md", "build/audio.mjs", "build/audio.wasm"]) cpSync(join(library, f), join(site, "seda-live", f), { recursive: true });
console.log("site/ is ready");
