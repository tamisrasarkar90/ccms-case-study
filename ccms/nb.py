"""A small multinomial Naive Bayes, written out so it runs with no ML libraries.

Used for the parts rules can't settle: which department owns a subject when the
respondents are generic (e.g. a District Collector + a liquor-shop prayer -> Home).
"""
import json
import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

STOP = set("the of and to in a an by its for on at is be with from as that this or petitioner petitioner's respondents respondent rep".split())


def tokens(text: str, prefix: str) -> List[str]:
    words = [w for w in re.findall(r"[a-z][a-z&'\-]+", text.lower()) if w not in STOP and len(w) > 2]
    out = [prefix + w for w in words]
    out += [prefix + a + "_" + b for a, b in zip(words, words[1:])]
    return out


class NaiveBayes:
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.classes: List[str] = []
        self.prior: Dict[str, float] = {}
        self.logp: Dict[str, Dict[str, float]] = {}
        self.unk: Dict[str, float] = {}

    def fit(self, docs: Iterable[List[str]], labels: Iterable[str]) -> "NaiveBayes":
        counts: Dict[str, Counter] = defaultdict(Counter)
        ndocs = Counter()
        vocab = set()
        for toks, y in zip(docs, labels):
            counts[y].update(set(toks))  # binary NB is more robust on templated text
            ndocs[y] += 1
            vocab.update(toks)
        self.classes = sorted(ndocs)
        total = sum(ndocs.values())
        V = len(vocab)
        for c in self.classes:
            self.prior[c] = math.log(ndocs[c] / total)
            denom = sum(counts[c].values()) + self.alpha * V
            self.logp[c] = {w: math.log((n + self.alpha) / denom) for w, n in counts[c].items()}
            self.unk[c] = math.log(self.alpha / denom)
        self.vocab = vocab
        return self

    def predict_proba(self, toks: List[str]) -> Dict[str, float]:
        toks = [t for t in set(toks) if t in self.vocab]
        scores = {}
        for c in self.classes:
            lp, unk = self.logp[c], self.unk[c]
            scores[c] = self.prior[c] + sum(lp.get(t, unk) for t in toks)
        m = max(scores.values())
        ex = {c: math.exp(s - m) for c, s in scores.items()}
        z = sum(ex.values())
        return {c: v / z for c, v in ex.items()}

    def top_terms(self, toks: List[str], cls: str, k: int = 5) -> List[str]:
        """Terms that pushed most towards cls (for 'show your working')."""
        others = [c for c in self.classes if c != cls]
        if not others:
            return []
        gain = []
        for t in set(toks):
            if t not in self.vocab:
                continue
            mine = self.logp[cls].get(t, self.unk[cls])
            rest = max(self.logp[o].get(t, self.unk[o]) for o in others)
            gain.append((mine - rest, t))
        gain.sort(reverse=True)
        return [t.split(":", 1)[-1].replace("_", " ") for g, t in gain[:k] if g > 0]

    def to_json(self) -> Dict:
        return {"alpha": self.alpha, "classes": self.classes, "prior": self.prior, "logp": self.logp, "unk": self.unk}

    @classmethod
    def from_json(cls, d: Dict) -> "NaiveBayes":
        nb = cls(d["alpha"])
        nb.classes, nb.prior, nb.logp, nb.unk = d["classes"], d["prior"], d["logp"], d["unk"]
        nb.vocab = set().union(*[set(v) for v in nb.logp.values()])
        return nb
