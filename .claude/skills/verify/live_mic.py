"""Guided live microphone session: prompts the speaker step by step, prints partials and endpoints
with their time, and saves the audio (WAV) plus the steps (JSON) for replay.py.

    uv run --group examples --with numpy python .claude/skills/verify/live_mic.py <preset> <out.wav>

Presets: basic (short words, a pause, a sentence, a whisper), hard (very short sounds, distance,
background noise). The user runs it with `!` so the prompts show up live in their terminal.
"""

import json
import sys
import wave

import numpy as np
import sounddevice as sd

import sedalib
from sedalib import Recognizer

SR = 16000
CHUNK = 512  # a typical microphone read, as in issue #2
PRESETS = {
    "basic": [
        (5, "sessizlik", "Sessiz kal (ortam gürültüsü ölçülüyor)."),
        (6, "evet", "Tek kelime, kısa ve hızlı söyle: 'evet'. Sonra sus."),
        (6, "hayır", "Tek kelime, kısa ve hızlı söyle: 'hayır'. Sonra sus."),
        (6, "bir iki üç", "Hızlıca, boşluk bırakmadan: 'bir iki üç'. Sonra sus."),
        (
            7,
            "evet ~1s hayır",
            "'evet' de, yaklaşık 1 saniye bekle, 'hayır' de. Sonra sus.",
        ),
        (8, "cümle", "Normal bir cümle: 'yarın sabah toplantı var'. Sonra sus."),
        (6, "fısıltı", "Fısıldayarak tek kelime: 'tamam'. Sonra sus."),
    ],
    "hard": [
        (5, "sessizlik", "Sessiz kal."),
        (5, "e", "Çok kısa bir ses çıkar: 'e'. Sonra sus."),
        (5, "hı", "Çok kısa: 'hı'. Sonra sus."),
        (5, "ha", "Çok kısa ve hızlı: 'ha'. Sonra sus."),
        (5, "yok", "Hızlıca 'yok' de. Sonra sus."),
        (
            6,
            "uzaktan evet",
            "Mikrofondan 1-2 metre uzaklaş, normal sesle 'evet' de. Sonra sus.",
        ),
        (6, "uzak fısıltı", "Uzaktan fısıltıyla 'tamam' de. Sonra sus."),
        (
            8,
            "gürültü+tamam",
            "Mikrofona dön, arkada ses olsun (müzik/video/klavye), 'tamam' de.",
        ),
        (6, "yalnız gürültü", "Arka plan sesi sürsün, sen konuşma."),
    ],
}


def main() -> None:
    preset, out = sys.argv[1], sys.argv[2]
    steps = PRESETS[preset]
    print("sedalib:", sedalib.__file__)
    stream = Recognizer.from_pretrained(vad=True).stream()
    print(f"endpoint_silence = {stream.endpoint_silence:.2f} s\n")
    recorded, t = [], 0.0
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32") as mic:
        for n, (seconds, _, prompt) in enumerate(steps, 1):
            print(f"--- Adım {n}/{len(steps)} ({seconds} s): {prompt}", flush=True)
            end, last, peak = t + seconds, "", 0.0
            while t < end:
                data, _ = mic.read(CHUNK)
                x = data[:, 0].copy()
                recorded.append(x)
                t += CHUNK / SR
                peak = max(peak, float(np.abs(x).max()))
                partial = stream.accept(x, sample_rate=SR)
                if partial != last:
                    print(f"    {t:6.2f} s  kısmi: {partial!r}")
                    last = partial
                if stream.is_endpoint:
                    via = "VAD" if stream._vad.ended else "yedek"
                    print(
                        f"    {t:6.2f} s  ENDPOINT ({via}): {stream.end_utterance()!r}"
                    )
                    last = ""
            print(
                f"    (adım sonu, en yüksek seviye {peak:.3f}, kalan kısmi {stream.text!r})\n"
            )
    audio = np.concatenate(recorded)
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(
            [{"seconds": s, "name": name} for s, name, _ in steps],
            f,
            ensure_ascii=False,
        )
    print("Kayıt:", out)


if __name__ == "__main__":
    main()
