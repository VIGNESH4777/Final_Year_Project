"""Step 5: clean OCR output, correct spelling, split into question-wise answers."""
from __future__ import annotations

import re
from functools import lru_cache

# Markers students write before an answer: "Q1", "Q.1", "Q 1)", "Ans 1", "Answer 2:", "1.", "2)", "(3)"
QUESTION_MARK = re.compile(
    r"^\s*(?:(?:q(?:uestion)?|ans(?:wer)?)\s*(?:no\.?|number)?\s*[.:\-]?\s*(\d{1,2})|\(?(\d{1,2})\s*[.)\]:])\s*[.,):\-]*\s*",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"[|_~`^]+", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    text = re.sub(r"([.,;:!?])(?=[A-Za-z])", r"\1 ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


@lru_cache(maxsize=1)
def _base_checker():
    from spellchecker import SpellChecker

    return SpellChecker(distance=2)


class SpellCorrector:
    """Dictionary spelling correction that prefers the exam's own vocabulary,
    so 'gradiant' becomes 'gradient' (from the reference answer) and not 'radiant'."""

    def __init__(self, domain_text: str = ""):
        from spellchecker import SpellChecker

        self.checker = SpellChecker(distance=2)
        self.checker.word_frequency.load_json(dict(_base_checker().word_frequency.dictionary))
        self.domain = {w for w in re.findall(r"[a-z]+", domain_text.lower()) if len(w) > 2}
        if self.domain:
            self.checker.word_frequency.load_words(list(self.domain) * 2000)
        self.changes: list[tuple[str, str]] = []

    def _fix(self, word: str) -> str:
        low = word.lower()
        if len(low) < 3 or not low.isalpha() or low in self.checker:
            return word
        # domain words within edit distance 2 win first
        best = None
        if self.domain:
            from difflib import get_close_matches
            m = get_close_matches(low, self.domain, n=1, cutoff=0.78)
            best = m[0] if m else None
        if best is None and len(low) >= 4:
            best = self.checker.correction(low)
        if not best or best == low:
            return word
        self.changes.append((word, best))
        if word[0].isupper():
            best = best.capitalize()
        return best

    def _known(self, w: str) -> bool:
        w = w.lower()
        return w in self.domain or w in self.checker

    def merge_fragments(self, text: str) -> str:
        """Re-join words that OCR split at wide letter gaps: 'overf tting' -> 'overfitting',
        'sim ple' -> 'simple', '1 abelled' -> 'labelled'."""
        from difflib import get_close_matches

        toks = text.split(" ")
        out, i = [], 0
        while i < len(toks):
            a = toks[i]
            if i + 1 < len(toks):
                b = toks[i + 1]
                ca, cb = a.strip(".,;:"), b.rstrip(".,;:")
                if ca.isalpha() or ca in ("1", "|"):
                    heads = [ca] if ca.isalpha() else ["l", "i"]
                    for h in heads:
                        joined = (h + cb).lower()
                        if not cb.isalpha() or len(joined) < 4 or (self._known(ca) and self._known(cb) and ca.isalpha()):
                            continue
                        hit = joined if self._known(joined) else None
                        if hit is None and self.domain and len(joined) >= 6:
                            m = get_close_matches(joined, self.domain, n=1, cutoff=0.86)
                            # the match must account for both fragments, not just one of them
                            hit = m[0] if m and len(m[0]) >= len(joined) - 1 else None
                        if hit:
                            word = hit.capitalize() if a[:1].isupper() else hit
                            self.changes.append((f"{a} {b}", word))
                            out.append(word + b[len(cb):]); i += 2
                            break
                    else:
                        out.append(a); i += 1
                    continue
            out.append(a); i += 1
        return " ".join(out)

    def correct(self, text: str) -> str:
        if re.match(r"\s*(name|roll|reg(ister)?\.? ?no|class|section|date)\b", text, re.I):
            return text  # header lines carry names / ids - never "correct" them
        text = self.merge_fragments(text)

        def repl(m: re.Match) -> str:
            w, before = m.group(0), text[:m.start()].rstrip()
            sentence_start = not before or before[-1] in ".!?:"
            if w[0].isupper() and not sentence_start and w.lower() not in self.domain:
                if self._known(w):
                    return w
                from difflib import get_close_matches  # proper noun unless it is a misspelt exam term
                m = get_close_matches(w.lower(), self.domain, n=1, cutoff=0.85) if self.domain else []
                if not m:
                    return w
                self.changes.append((w, m[0]))
                return m[0].capitalize()
            return self._fix(w)

        return re.sub(r"[A-Za-z]+", repl, text)


_DIGIT_FIX = str.maketrans({"I": "1", "l": "1", "|": "1", "/": "1", "!": "1", "i": "1", "S": "5", "s": "5",
                            "Z": "2", "z": "2", "O": "0", "o": "0", "B": "8", "g": "9", "q": "9"})
_MARKER_OCR = re.compile(r"^\s*(q|Q|ans|Ans|ANS)\s*[.:]?\s*([0-9Il|/!iSsZzOoBgq]{1,2})(?=\s*[.,):\-]|\s)")


def fix_marker(line: str) -> str:
    """Repair OCR confusions in question markers: 'Q/.' -> 'Q1.', 'QI)' -> 'Q1)', 'Ans S' -> 'Ans 5'."""
    m = _MARKER_OCR.match(line)
    if not m:
        return line
    num = m.group(2).translate(_DIGIT_FIX)
    if not num.isdigit():
        return line
    return line[:m.start(2)] + num + line[m.end(2):]


def segment_answers(text: str, question_numbers: list[int]) -> dict[int, str]:
    """Split the whole script text into {question_number: answer}.

    Uses explicit markers ("Q1", "Ans 2", "3.") at the start of a line. Markers
    for numbers that are not in the exam are treated as normal text (e.g. a
    numbered list inside an answer). If no markers are found and the exam has
    a single question, the whole text is that answer.
    """
    wanted = set(question_numbers)
    answers: dict[int, list[str]] = {}
    current: int | None = None
    expected = sorted(wanted)
    for raw in text.splitlines():
        line = fix_marker(raw.strip())
        if not line:
            continue
        m = QUESTION_MARK.match(line)
        num = int(m.group(1) or m.group(2)) if m else None
        # numbered list items inside an answer: only accept a marker that is a new,
        # unseen question number, or the explicit Q/Ans form
        explicit = bool(m and m.group(1))
        if explicit and num not in wanted:
            # "Q9." on a 4-question paper is almost always a misread digit (4/9, 1/7, 3/8 ...):
            # an explicit Q/Ans marker starts the next question that has no answer yet.
            pending = [q for q in expected if q not in answers and (current is None or q > current)]
            num = pending[0] if pending else num
        if num in wanted and (explicit or num not in answers) and (explicit or current is None or num > current):
            current = num
            answers.setdefault(current, [])
            rest = line[m.end():].strip()
            if rest:
                answers[current].append(rest)
        elif current is not None:
            answers[current].append(line)
        elif len(expected) == 1:
            current = expected[0]
            answers.setdefault(current, []).append(line)
    if not answers and len(expected) == 1:
        answers[expected[0]] = [text]
    return {q: normalize(" ".join(answers.get(q, []))) for q in expected}
