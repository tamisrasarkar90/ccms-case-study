"""Decide party + department for a parsed petition, with confidence, evidence and review flags."""
import json
import os
from typing import Dict, List, Optional

from .knowledge import DEPARTMENTS, tag_respondent
from .nb import NaiveBayes, tokens
from .parse import Petition

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model", "model.json")
REVIEW_BELOW = 0.75
NAMED_WEIGHT = 0.8  # same, when a respondent names the Secretariat department outright
RULE_WEIGHT = 0.5  # share of the department score that comes from respondent rules (tuned in scripts/train.py)


def doc_tokens(pet: Petition) -> List[str]:
    return tokens(" ".join(pet.respondents), "r:") + tokens(pet.prayer or "", "p:")


class Classifier:
    def __init__(self, model: Optional[Dict] = None):
        if model is None and os.path.exists(MODEL_PATH):
            with open(MODEL_PATH) as f:
                model = json.load(f)
        model = model or {}
        self.dept_nb = NaiveBayes.from_json(model["dept"]) if "dept" in model else None
        self.subject_nb = NaiveBayes.from_json(model["subject"]) if "subject" in model else None
        self.rule_weight = model.get("rule_weight", RULE_WEIGHT)
        self.named_weight = model.get("named_weight", NAMED_WEIGHT)
        self.version = model.get("version", "rules-only")

    # ------------------------------------------------------------------ party
    def _party(self, pet: Petition, tags: List[Dict], flags: List[str]):
        kinds = [t["party"] for t in tags]
        has_s, has_c, has_p = "State" in kinds, "Central" in kinds, "Private" in kinds
        if has_s and has_c:
            # Union of India is often added as a formal party to a State matter (and vice versa).
            # Let the prayer decide, but always send these to a person.
            flags.append("both State and Union Government are respondents")
            probs = self.subject_nb.predict_proba(tokens(pet.prayer or "", "p:")) if self.subject_nb else {"State": 0.5}
            ps = probs.get("State", 0.5)
            # missing a State case is the costly mistake -> lean to State
            if ps >= 0.35:
                return "State", 0.55 + 0.35 * ps
            return "Central", 0.55 + 0.35 * (1 - ps)
        if has_s:
            if has_p:
                # a State authority is a respondent -> the State must answer even if a private
                # party is listed first (labels often got this wrong)
                return "State", 0.93
            return "State", 0.97
        if has_c:
            return "Central", 0.95 if not has_p else 0.92
        if has_p:
            looks_state = [t for t in tags if not t["known_lookalike"]
                           and ("tamil nadu" in t["text"].lower() or "government" in t["text"].lower())]
            if looks_state:
                flags.append("private body with a government-sounding name: %s" % looks_state[0]["text"][:60])
                return "Private", 0.8
            return "Private", 0.95
        flags.append("could not identify any respondent")
        return "State", 0.3

    # ------------------------------------------------------------- department
    def _department(self, pet: Petition, tags: List[Dict], flags: List[str]):
        votes: Dict[str, float] = {}
        state_tags = [t for t in tags if t["party"] == "State"]
        named_list = [t["named_department"] for t in state_tags if t["named_department"]]
        if named_list:
            # use only the departments written out in the cause title
            for i, d in enumerate(named_list):
                votes[d] = max(votes.get(d, 0), 1.15 if i == 0 else 1.0)
            state_tags = []
        for i, t in enumerate(state_tags):
            bonus = 1.15 if i == 0 else 1.0  # the first State respondent is usually the main one
            for d, w in t["department_votes"].items():
                votes[d] = max(votes.get(d, 0), w * bonus)
        total = sum(votes.values())
        rule = {d: v / total for d, v in votes.items()} if total else {}

        nb = self.dept_nb.predict_proba(doc_tokens(pet)) if self.dept_nb else {}
        named = bool(named_list)
        # a department written out in the cause title ("..., Energy Department, Fort St. George")
        # is the strongest evidence we have; office titles (Collector, Tahsildar) are weaker
        w = (self.named_weight if named else self.rule_weight) if rule else 0.0
        if not nb:
            w = 1.0
        score = {d: w * rule.get(d, 0) + (1 - w) * nb.get(d, 0) for d in set(rule) | set(nb)}
        if not score:
            flags.append("no department signal found")
            return None, 0.0, None
        ranked = sorted(score.items(), key=lambda kv: -kv[1])
        best, top = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        conf = min(0.99, top + 0.5 * (top - second))
        rule_best = max(rule, key=rule.get) if rule else None
        nb_best = max(nb, key=nb.get) if nb else None
        if rule_best and nb_best and rule_best != nb_best and nb[nb_best] > 0.6 and rule[rule_best] > 0.6:
            flags.append("respondents point to %s but the subject points to %s" % (rule_best, nb_best))
            conf = min(conf, 0.6)
        if best not in DEPARTMENTS:
            flags.append("department not in departments.csv")
            return None, 0.0, None
        return best, conf, rule_best

    # ------------------------------------------------------------------ main
    def classify(self, pet: Petition) -> Dict:
        flags: List[str] = []
        if "no_text_layer" in pet.problems:
            return {
                "party": "State", "department": None, "confidence": 0.0, "needs_review": True,
                "evidence": "",
                "reason": "No readable text in the PDF (scanned image?). Needs OCR or manual check.",
            }
        if "respondents_not_found" in pet.problems:
            flags.append("cause title not found; read the whole text")
            # fall back to the first part of the document so rules still get a chance
            pet.respondents = [pet.text[:1500]]

        tags = [tag_respondent(r) for r in pet.respondents]
        party, p_conf = self._party(pet, tags, flags)

        department, d_conf = None, 1.0
        if party == "State":
            department, d_conf, _ = self._department(pet, tags, flags)
        confidence = round(p_conf * (d_conf if party == "State" else 1.0), 2)

        relied = [t for t in tags if t["party"] == party] or tags
        if party == "State" and department:
            hit = [t for t in relied if department in t["department_votes"]]
            relied = hit + [t for t in relied if t not in hit]
        ev = ["Respondent: " + t["text"] for t in relied[:3]]
        if pet.prayer:
            ev.append("Prayer: " + pet.prayer[:200])
        needs_review = confidence < REVIEW_BELOW or bool(flags) or (party == "State" and department is None)

        if party == "State":
            reason = "State respondent(s) listed; %s owns the subject." % (department or "department unclear")
        elif party == "Central":
            reason = "Only Union Government bodies are contesting respondents."
        else:
            reason = "Respondents are private persons or bodies; no Government authority is a party."
        if flags:
            reason += " Check: " + "; ".join(flags) + "."
        return {
            "party": party,
            "department": department,
            "confidence": confidence,
            "needs_review": bool(needs_review),
            "evidence": "\n".join(ev),
            "reason": reason,
            "respondents": [{"text": t["text"], "type": t["party"]} for t in tags],
        }
