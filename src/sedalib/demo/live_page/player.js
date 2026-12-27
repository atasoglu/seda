// Plays the parts of one turn back to back and knows how much of each was heard.
export class Playback {
  constructor(context, destination = context.destination, rate = 48000) { this.context = context; this.rate = rate; this.gain = context.createGain(); this.gain.connect(destination); this.sources = []; this.parts = new Map(); this.end = 0; this.stoppedAt = null; }
  get now() { return this.context.currentTime - (this.context.outputLatency || 0); }
  get playing() { return this.stoppedAt === null && this.context.currentTime < this.end; }
  // Returns the time (performance.now) at which this block is heard
  push(part, samples) {
    const c = this.context, b = c.createBuffer(1, samples.length, this.rate); b.copyToChannel(samples, 0); const s = c.createBufferSource(); s.buffer = b; s.connect(this.gain);
    const at = Math.max(c.currentTime + 0.005, this.end); s.start(at); this.end = at + b.duration; this.sources.push(s);
    const p = this.parts.get(part) ?? { start: at }; p.end = this.end; this.parts.set(part, p);
    return performance.now() + (at - c.currentTime + (c.outputLatency || 0)) * 1000;
  }
  heard(part) { const p = this.parts.get(part); return p ? Math.max(0, Math.min(p.end, this.stoppedAt ?? this.now) - p.start) : 0; }
  duck(on) { if (this.stoppedAt === null) this.gain.gain.setTargetAtTime(on ? 0.2 : 1, this.context.currentTime, 0.01); }
  stop() { if (this.stoppedAt !== null) return; this.stoppedAt = this.now; this.gain.gain.value = 0; for (const s of this.sources) try { s.stop(); } catch {} this.sources = []; }
}
