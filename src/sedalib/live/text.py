"""Text rules of the live model: whole sentences out of streamed text, and which utterances are plain courtesy."""

import re

_END = re.compile(r"[.!?…]+[\"'”’)\]]*\s+(?=\S)")
_LIST_MARK = re.compile(r"^\s*(?:[-*•#]+|\d{1,2}[.)])\s+")


def split_sentences(text: str) -> tuple[list[str], str]:
    """Whole sentences and the rest. "3. bitiren" (number, period, small letter) is not a sentence end."""
    out, start = [], 0
    for m in _END.finditer(text):
        ordinal = m.group()[0] == "." and m.group()[1] != "."
        if (
            ordinal
            and re.search(r"\d$", text[start : m.start()])
            and text[m.end()].islower()
        ):
            continue
        out.append(text[start : m.end()].strip())
        start = m.end()
    return [s for s in out if s], text[start:]


def tidy(sentence: str) -> str:
    """Remove list marks and formatting, which are not read aloud."""
    return re.sub(
        r"\s+", " ", re.sub(r"[*_#`]+", "", _LIST_MARK.sub("", sentence))
    ).strip()


def _lower(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower()


def words(text: str) -> list[str]:
    return re.findall(r"\w+", _lower(text))


_COURTESY = {
    "greeting": "merhaba|merhabalar|selam|selamlar|günaydın|iyi günler|iyi akşamlar|tünaydın|hoş bulduk|hey|alo",
    "wellbeing": "ne haber|naber|nasılsın|nasılsınız|nasıl gidiyor|nasıl gidiyor hayat|iyi misin|iyi misiniz|"
    "ne var ne yok|ne yapıyorsun|ne yapıyorsunuz|napıyorsun|keyifler nasıl|sen nasılsın|siz nasılsınız|"
    "günün nasıl geçiyor",
    "fine": "iyiyim|ben de iyiyim|ben iyiyim|çok iyiyim|fena değilim|iyidir|bendeniz iyiyim",
    "thanks": "teşekkürler|teşekkür ederim|teşekkür ediyorum|çok teşekkürler|çok teşekkür ederim|sağ ol|sağol|"
    "sağ olun|eyvallah|eline sağlık|çok yardımcı oldun|çok yardımcı oldunuz|çok sağ ol",
    "goodbye": "görüşürüz|sonra görüşürüz|hoşça kal|hoşçakal|hoşça kalın|kendine iyi bak|kendinize iyi bakın|"
    "iyi geceler|bay bay|güle güle",
    "approval": "tamam|tamamdır|anladım|peki|olur|güzel|çok güzel|çok iyi|süper|harika|yeterli|"
    "bu kadar yeterli|baya iyi|bayağı iyi",
}
_FILLERS = {
    "ya",
    "ee",
    "e",
    "ıı",
    "ı",
    "eee",
    "hmm",
    "canım",
    "seda",
    "seninle",
    "gayet",
    "valla",
    "vallahi",
    "çok",
    "işte",
    "o",
    "zaman",
    "iyi",
}


def _plain(text: str) -> list[str]:
    return re.findall(r"[a-zçğıöşü]+|\d+", _lower(text).replace("'", ""))


_PHRASES = sorted(
    (
        (tuple(_plain(p)), kind)
        for kind, line in _COURTESY.items()
        for p in line.split("|")
    ),
    key=lambda x: -len(x[0]),
)


def _near(a: str, b: str) -> bool:
    """One letter off, long words only: "nasısın"."""
    if a == b:
        return True
    if len(b) < 6 or abs(len(a) - len(b)) > 1 or a[:2] != b[:2]:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = next((i for i in range(len(a)) if a[i] != b[i]), len(a))
    return a[i:] == b[i + 1 :] or (len(a) == len(b) and a[i + 1 :] == b[i + 1 :])


def is_small_talk(text: str, previous: str = "") -> bool:
    """True only if every word belongs to a known courtesy. ``previous`` is what the assistant said last."""
    w, kinds, i = _plain(text), set(), 0
    if not w or len(w) > 14:
        return False
    while i < len(w):
        for phrase, kind in _PHRASES:
            if len(phrase) <= len(w) - i and all(
                map(_near, w[i : i + len(phrase)], phrase)
            ):
                kinds.add(kind)
                i += len(phrase)
                break
        else:
            if w[i] not in _FILLERS:
                return False
            i += 1
    # "tamam" may answer a question
    asked = "?" in text or not previous or previous.rstrip().endswith("?")
    return bool(kinds) and not (kinds == {"approval"} and asked)


_STOP = {
    "dur",
    "durdur",
    "durun",
    "dursana",
    "sus",
    "susun",
    "sussana",
    "yeter",
    "kes",
    "bekle",
    "bekleyin",
}
_AROUND = {
    "tamam",
    "tamamdır",
    "lütfen",
    "artık",
    "bir",
    "dakika",
    "saniye",
    "hadi",
    "ya",
    "şimdi",
    "seda",
    "hop",
    "hey",
    "ok",
    "peki",
    "orada",
    "burada",
    "az",
    "biraz",
}
_WAIT = {
    "bir dakika",
    "bir saniye",
    "tamam bir dakika",
    "hop bir dakika",
    "bir dakika bir dakika",
    "bir dakika lütfen",
    "bir saniye lütfen",
}
_SHORT = {
    "evet",
    "hayır",
    "yok",
    "var",
    "dur",
    "durun",
    "sus",
    "bekle",
    "yeter",
    "tamam",
    "tamamdır",
    "olur",
    "olmaz",
    "peki",
    "neden",
    "niye",
    "niçin",
    "nasıl",
    "anladım",
    "başka",
    "devam",
    "kapat",
    "merhaba",
    "selam",
    "teşekkürler",
    "sağol",
    "lütfen",
    "doğru",
    "yanlış",
    "aynen",
    "harika",
    "güzel",
    "süper",
    "günaydın",
    "hoşçakal",
    "görüşürüz",
    "efendim",
    "kim",
    "ne",
    "nerede",
}


def is_stop(text: str) -> bool:
    """ "dur", "sus", "tamam yeter": only if nothing else is said. "dur bir de şunu sorayım" is a new question."""
    w = _plain(text)
    return (
        0 < len(w) <= 5
        and all(x in _STOP or x in _AROUND for x in w)
        and (any(x in _STOP for x in w) or " ".join(w) in _WAIT)
    )


def is_stop_remainder(text: str) -> bool:
    """What echo cancellation left of a stop word: "artık". Only for speech that has already cut the assistant off."""
    w = _plain(text)
    return 0 < len(w) <= 3 and all(x in _STOP or x in _AROUND for x in w)


_KNOWN = (
    _SHORT
    | set(words(" ".join(_COURTESY.values())))
    | {
        "kaç",
        "kaçta",
        "kaça",
        "hangi",
        "hangisi",
        "nereye",
        "nereden",
        "nerden",
        "nerde",
        "nedir",
        "kimin",
        "kimi",
        "kime",
        "mi",
        "mı",
        "on",
        "iki",
        "üç",
        "beş",
        "altı",
        "yedi",
        "dokuz",
        "otuz",
        "kırk",
        "elli",
        "yüz",
        "bin",
        "ay",
        "yıl",
        "gün",
        "su",
        "at",
        "ev",
        "iş",
        "aç",
        "kız",
        "durum",
        "sonsuz",
    }
)
_LIKE_STOP = re.compile(r"^.{1,3}$|sus|[st]uzu?$|sız$|^dur|dur$|kes")


def is_unclear_interruption(text: str) -> bool:
    """One word that cut the assistant off and makes no sense: mostly a "sus" or "dur" that was misheard
    ("mutsuz", "husus", "bu dur"). Other single words ("Ankara", "neden") are answered."""
    w = _plain(text)
    if len(w) == 2 and w[0] == "bu":  # often heard before a short word
        w = w[1:]
        if w[0] in _STOP:
            return True
    return len(w) == 1 and w[0] not in _KNOWN and bool(_LIKE_STOP.search(w[0]))


def is_not_speech(text: str, score: float) -> bool:
    """No words, or one unknown word that the voice detector was unsure about."""
    w = words(text)
    return not w or (score < 0.8 and len(w) < 2 and w[0] not in _SHORT)
