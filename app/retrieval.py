"""Loads the handbook, splits it by section and ranks sections with BM25.

BM25 is enough for a small, well-titled corpus: it needs no API key, no model
download and no vector database. `python -m eval.run` measures how well it does.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

K1 = 1.5
B = 0.75
# A word in the section title says more about the section than one in its body.
TITLE_WEIGHT = 3
# The best section must cover this share of the question's IDF weight, or the
# search returns nothing and the assistant says the handbook has no answer.
MIN_COVERAGE = 0.3

STOPWORDS = frozenset(
    "a about after all am an and any anyone are as at be been before by can do does for from get "
    "has have how i if in is it its long many me much my need now of on or our should someone tell than that "
    "the there they this to up us want was we what when where which who will with you your".split()
)
# Words employees use for words the handbook uses.
SYNONYMS = {
    "holiday": "leave",
    "vacation": "leave",
    "pto": "leave",
    "wfh": "remote",
    "reimburse": "claim",
    "refund": "claim",
    "resign": "notice",
    "quit": "notice",
    "maternity": "parental",
    "paternity": "parental",
    "2fa": "authentication",
    "ill": "sick",
    "food": "meal",
    "stole": "stolen",
}


def stem(word: str) -> str:
    """A light suffix stripper: enough to match claim, claims, claimed and claiming."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and not word.endswith("ss") and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


_STEMMED_SYNONYMS = {stem(key): stem(value) for key, value in SYNONYMS.items()}


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower().replace("'s", "").replace(",", ""))
    stems = (stem(word) for word in words if word not in STOPWORDS)
    return [_STEMMED_SYNONYMS.get(word, word) for word in stems]


@dataclass(frozen=True)
class Section:
    id: str
    document: str
    title: str
    text: str


@dataclass(frozen=True)
class Hit:
    section: Section
    score: float


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def load_sections(folder: Path) -> list[Section]:
    sections = []
    for path in sorted(folder.glob("*.md")):
        head, *parts = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)
        document = head.strip().removeprefix("# ").splitlines()[0]
        for part in parts:
            title, _, body = part.partition("\n")
            sections.append(Section(f"{path.stem}#{slug(title)}", document, title.strip(), body.strip()))
    return sections


class HandbookIndex:
    def __init__(self, sections: list[Section]):
        if not sections:
            raise ValueError("The handbook has no sections to index")
        self.sections = sections
        self._by_id = {section.id: section for section in sections}
        self._counts = [
            Counter(tokenize(f"{s.document} {s.title}") * TITLE_WEIGHT + tokenize(s.text)) for s in sections
        ]
        self._lengths = [counts.total() for counts in self._counts]
        self._average = sum(self._lengths) / len(sections)
        self._frequency = Counter(term for counts in self._counts for term in counts)

    def _idf(self, term: str) -> float:
        n = self._frequency[term]
        return math.log(1 + (len(self.sections) - n + 0.5) / (n + 0.5))

    def get(self, section_id: str) -> Section | None:
        return self._by_id.get(section_id)

    def search(self, query: str, limit: int = 3) -> list[Hit]:
        terms = set(tokenize(query))
        if not terms:
            return []
        total = sum(self._idf(term) for term in terms)
        ranked = []
        for section, counts, length in zip(self.sections, self._counts, self._lengths):
            matched = [term for term in terms if counts[term]]
            if not matched or sum(self._idf(term) for term in matched) / total < MIN_COVERAGE:
                continue
            norm = K1 * (1 - B + B * length / self._average)
            score = sum(self._idf(t) * counts[t] * (K1 + 1) / (counts[t] + norm) for t in matched)
            ranked.append(Hit(section, round(score, 3)))
        ranked.sort(key=lambda hit: (-hit.score, hit.section.id))
        return ranked[:limit]
