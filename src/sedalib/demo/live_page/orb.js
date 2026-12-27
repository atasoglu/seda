// The sphere. Every state is a set of numbers, and the drawing glides from one set to the next.
const STATES = {             // r radius  glow light around it  wave surface height  lobes  turn speed  breath  life strength of the inner lights
  still:     { r: 100, glow: .55, wave: 1.5, lobes: 3, turn: .25, breath: .025, life: .55 },
  loading:   { r: 98, glow: .5, wave: 2, lobes: 3, turn: .6, breath: .015, life: .6 },
  off:       { r: 96, glow: .28, wave: 1, lobes: 3, turn: .12, breath: .015, life: .25 },
  waiting:   { r: 102, glow: .6, wave: 3, lobes: 3, turn: .4, breath: .045, life: .6 },
  listening: { r: 108, glow: .75, wave: 6, lobes: 5, turn: 1.1, breath: .02, life: .75 },
  thinking:  { r: 92, glow: .7, wave: 9, lobes: 3, turn: 2.4, breath: .035, life: 1 },
  speaking:  { r: 106, glow: 1, wave: 5, lobes: 4, turn: .9, breath: .01, life: .9 },
};
const TAU = Math.PI * 2, clear = (color) => `rgb(from ${color} r g b / 0)`;     // "transparent" is black without opacity and would leave a grey edge
// The drawing shares the graphics card with the language model, so it stays small and slows down while the model works
export function createOrb(box) {
  const canvas = box.firstElementChild, c = canvas.getContext("2d"), still = matchMedia("(prefers-reduced-motion: reduce)"), now = { ...STATES.still, progress: 0, arc: 0, scale: .6 }, rings = [];
  let state = "still", level = 0, smooth = 0, progress = null, time = 0, last = 0, nextRing = 0, angle = 0, span = 0;
  const fit = (px) => { if (px === span) return; span = px; canvas.width = canvas.height = Math.round(px * Math.min(2, devicePixelRatio)); canvas.style.cssText = `width:${px}px;height:${px}px;left:${-px / 2}px;top:${-px / 2}px`; };
  const path = (r, wave, lobes, a) => { c.beginPath(); for (let i = 0; i <= 120; i++) { const t = (i / 120) * TAU, d = r + wave * (Math.sin(lobes * t + a) * .6 + Math.sin((lobes + 2) * t - a * 1.3) * .4); c.lineTo(Math.cos(t) * d, Math.sin(t) * d); } c.closePath(); };
  const light = (x, y, r0, r1, stops) => { const g = c.createRadialGradient(x, y, r0, x, y, r1); for (const [at, color] of stops) g.addColorStop(at, color); return g; };
  function draw(ms) {
    requestAnimationFrame(draw); if (document.hidden || ((state === "thinking" || state === "listening") && ms - last < 32)) return; const dt = Math.min(.05, (ms - last) / 1000); last = ms;
    const style = getComputedStyle(box), color = (n) => style.getPropertyValue(n), goal = STATES[state], k = still.matches ? 1 : 1 - Math.exp(-dt * 5);
    for (const p in goal) now[p] += (goal[p] - now[p]) * k; now.scale += ((parseFloat(color("--s")) || 1) - now.scale) * (still.matches ? 1 : 1 - Math.exp(-dt * 4.5));
    now.arc += ((progress === null ? 0 : 1) - now.arc) * k; now.progress += ((progress ?? now.progress) - now.progress) * k; smooth += (level - smooth) * (1 - Math.exp(-dt * (level > smooth ? 22 : 7)));
    if (!still.matches) { time += dt; angle += now.turn * dt; }
    fit(now.scale < .33 ? 170 : 480); const loud = Math.min(1, smooth * 6), r = now.r * (1 + now.breath * Math.sin(time * 1.6)) + loud * 15, size = canvas.width, z = (size / span) * now.scale, line = 1 / Math.max(.45, now.scale), wave = now.wave * (1 + loud * 2.2), lobes = Math.round(now.lobes);
    c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, size, size); c.setTransform(z, 0, 0, z, size / 2, size / 2); const [high, mid, deep, abyss, halo] = ["--tile-1", "--tile-2", "--tile-3", "--tile-4", "--halo"].map(color);

    c.globalAlpha = Math.min(1, now.glow * (.75 + loud * .5) * (1 + .12 * Math.sin(time * 1.6))); c.fillStyle = light(0, 0, r * .7, Math.min(236, r * 2.2), [[0, halo], [.45, `color-mix(in oklab, ${halo} 38%, ${clear(halo)})`], [1, clear(halo)]]); c.fillRect(-240, -240, 480, 480);
    c.save(); c.globalAlpha = .5; c.translate(0, r * 1.18); c.scale(1, .2); c.fillStyle = light(0, 0, 0, r * .95, [[0, abyss], [1, clear(abyss)]]); c.beginPath(); c.arc(0, 0, r, 0, TAU); c.fill(); c.restore();      // shadow on the ground

    if (state === "speaking" && loud > .22 && time > nextRing && !still.matches) { rings.push({ r: r + 4, a: .6 }); nextRing = time + .42; }
    c.strokeStyle = mid; c.lineWidth = 2 * line; for (const g of rings) { g.r += dt * 66; g.a -= dt * .38; c.globalAlpha = Math.max(0, g.a); c.beginPath(); c.arc(0, 0, g.r, 0, TAU); c.stroke(); } while (rings[0]?.a <= 0) rings.shift();

    c.globalAlpha = 1; path(r, wave, lobes, angle); c.save(); c.clip();
    c.fillStyle = light(-r * .34, -r * .42, r * .05, r * 1.62, [[0, high], [.32, mid], [.68, deep], [1, abyss]]); c.fillRect(-r * 1.4, -r * 1.4, r * 2.8, r * 2.8);                                               // glazed body, lit from the upper left
    c.globalCompositeOperation = "screen";
    for (let i = 0; i < 3; i++) { const a = angle * (i % 2 ? -.8 : 1) + i * 2.1, d = r * (.38 + .12 * Math.sin(time * .9 + i)), x = Math.cos(a) * d, y = Math.sin(a) * d * .8; c.globalAlpha = now.life * (.38 + loud * .4); c.fillStyle = light(x, y, 0, r * .62, [[0, i === 1 ? high : mid], [1, clear(i === 1 ? high : mid)]]); c.fillRect(-r * 1.4, -r * 1.4, r * 2.8, r * 2.8); }   // lights moving inside
    c.globalAlpha = .55; c.fillStyle = light(r * .18, r * .34, r * .78, r * 1.22, [[0, clear(high)], [1, high]]); c.fillRect(-r * 1.4, -r * 1.4, r * 2.8, r * 2.8);                                                 // light coming back from below
    c.globalCompositeOperation = "source-over"; c.restore();
    c.save(); c.globalAlpha = .85; c.translate(-r * .36, -r * .5); c.rotate(-.62); c.scale(1, .5); c.fillStyle = light(0, 0, 0, r * .36, [[0, "rgb(255 255 255 / .95)"], [.35, "rgb(255 255 255 / .4)"], [1, "rgb(255 255 255 / 0)"]]); c.beginPath(); c.arc(0, 0, r * .36, 0, TAU); c.fill(); c.restore();   // highlight

    if (now.arc > .01) { c.lineCap = "round"; c.lineWidth = 6; c.strokeStyle = deep; c.globalAlpha = .22 * now.arc; c.beginPath(); c.arc(0, 0, 142, 0, TAU); c.stroke(); c.strokeStyle = mid; c.globalAlpha = now.arc; c.beginPath(); c.arc(0, 0, 142, -TAU / 4, -TAU / 4 + TAU * Math.max(.002, now.progress)); c.stroke(); }
  }
  requestAnimationFrame(draw);
  // progress: 0 to 1, or null for no arc
  return { set(s, l = 0, p = null) { state = s; level = l; progress = p; } };
}
