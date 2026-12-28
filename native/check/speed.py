"""Time the text side of a turn on this computer, without the prompt cache, with it, and with prime() as in a spoken turn.

    python native/check/speed.py MODEL ENGINE [repeats]

Milliseconds after the user's text is known: the router's decision, the Talker's sentence (it goes to the voice, so it
decides when the first sound comes), the Reasoner's first token and the first sentence of the answer.
"""

import sys
from statistics import median

from conversation import TURNS

from sedalib.live import LiveModel
from sedalib.live.engine import Engine

path, native = sys.argv[1:3]
repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 5
POINTS = ("route", "talker", "reasoner_token", "answer")


def load(cache):
    group = Engine.group
    if not cache:
        Engine.group = lambda *a, kept=0, **o: group(*a, **o)
    try:
        return LiveModel(path, native)
    finally:
        Engine.group = group


def turn(m, history, text, seed):
    seen = {}
    for e in m.reply(text, history, seed=seed):
        seen.setdefault(e.kind, e.seconds)
        if e.kind == "done":
            seen |= e.info
    return seen


models = {"no cache": load(False), "cache": load(True), "cache + prime": load(True)}
for m in models.values():
    turn(m, [], TURNS[1][0], 0)  # the first turn is slow
print(f"{'turn':>4} {'':14}" + "".join(f"{p:>16}" for p in POINTS) + "   tokens read")
for n in (1, 5, 9, 13, 17):
    history = [(q, a, None) for q, a in TURNS[:n]]
    rows = {name: [] for name in models}
    for seed in range(repeats):
        for name, m in models.items():
            before = TURNS[: n - 1]
            m.prime(before)  # where the turn before this one left the memory
            if name.endswith("prime"):
                m.prime(history)
            rows[name].append(turn(m, history, TURNS[n][0], seed))
    for name, seen in rows.items():
        cells = []
        for p in POINTS:
            x = [s[p] for s in seen if p in s]
            cells.append(f"{1000 * median(x):16.0f}" if x else f"{'-':>16}")
        tokens = median(s["prompt_read"] for s in seen)
        print(f"{n + 1:4} {name:14}" + "".join(cells) + f"{tokens:14.0f}", flush=True)
