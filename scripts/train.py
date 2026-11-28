"""Study the labels, train the department/subject models, evaluate, and write the model.

    python scripts/train.py data/texts.json data/labels.csv

Outputs
  model/model.json          trained model used by the API
  reports/label_audit.csv   every label we think is wrong or unusable, with the reason
  reports/metrics.json      held-out results
"""
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ccms.classifier import Classifier, doc_tokens  # noqa: E402
from ccms.knowledge import DEPARTMENTS, canonical_department, tag_respondent  # noqa: E402
from ccms.nb import NaiveBayes, tokens  # noqa: E402
from ccms.parse import parse_text  # noqa: E402

TODAY = "2026-11-28"


def rule_party(tags):
    kinds = {t["party"] for t in tags}
    if "State" in kinds and "Central" in kinds:
        return "Mixed"
    for k in ("State", "Central", "Private"):
        if k in kinds:
            return k
    return None


def bucket(name, k=5):
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % k


def main(texts_path, labels_path):
    texts = json.load(open(texts_path))
    rows = list(csv.DictReader(open(labels_path)))
    docs = {}
    for r in rows:
        v = texts[r["file"]]
        pet = parse_text(v["text"], v["pages"])
        tags = [tag_respondent(x) for x in pet.respondents]
        docs[r["file"]] = dict(row=r, pet=pet, tags=tags, rp=rule_party(tags))

    # ---------------------------------------------------------------- label audit
    audit = []
    for f, d in docs.items():
        r = d["row"]
        issues = []
        dept_raw = r["department"]
        dept = canonical_department(dept_raw) if dept_raw else None
        if dept_raw and dept_raw not in DEPARTMENTS:
            issues.append("old department name '%s' -> '%s'" % (dept_raw, dept))
        if r["party"] == "State" and not dept_raw:
            issues.append("State case with no department")
        if r["labelled_on"] > TODAY:
            issues.append("label dated in the future (%s)" % r["labelled_on"])
        rp = d["rp"]
        if rp in ("State", "Central", "Private") and rp != r["party"]:
            issues.append("label says %s but respondents are %s (%s)" % (
                r["party"], rp, "; ".join(t["text"][:50] for t in d["tags"])))
        if rp == "Mixed":
            issues.append("both State and Union respondents: label %s is a judgement call" % r["party"])
        d["dept"] = dept
        d["party_clean"] = rp if rp in ("State", "Central", "Private") else r["party"]
        d["suspect_party"] = rp in ("State", "Central", "Private") and rp != r["party"]
        if issues:
            audit.append(dict(file=f, labelled_by=r["labelled_by"], labelled_on=r["labelled_on"],
                              party=r["party"], department=dept_raw, issues=" | ".join(issues)))

    os.makedirs("reports", exist_ok=True)
    with open("reports/label_audit.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audit[0].keys()))
        w.writeheader()
        w.writerows(audit)

    by = Counter(r["labelled_by"] for r in rows)
    wrong_party = Counter(d["row"]["labelled_by"] for d in docs.values() if d["suspect_party"])
    print("labels audited: %d rows flagged of %d" % (len(audit), len(rows)))
    print("party labels contradicted by respondents, per labeller:",
          {k: "%d/%d" % (wrong_party[k], by[k]) for k in sorted(by)})

    # ---------------------------------------------------------------- training
    def train(files):
        dX, dy, sX, sy = [], [], [], []
        for f in files:
            d = docs[f]
            if d["party_clean"] == "State" and d["dept"] and not d["suspect_party"]:
                dX.append(doc_tokens(d["pet"]))
                dy.append(d["dept"])
            if d["rp"] in ("State", "Central") and not d["suspect_party"]:
                sX.append(tokens(d["pet"].prayer or "", "p:"))
                sy.append(d["rp"])
        return {"dept": NaiveBayes().fit(dX, dy).to_json(), "subject": NaiveBayes().fit(sX, sy).to_json()}

    def evaluate(clf, files):
        m = Counter()
        conf = defaultdict(Counter)
        for f in files:
            d = docs[f]
            out = clf.classify(parse_text(d["pet"].text, d["pet"].pages))
            raw_p, clean_p = d["row"]["party"], d["party_clean"]
            m["n"] += 1
            m["party_vs_raw"] += out["party"] == raw_p
            m["party_vs_audited"] += out["party"] == clean_p
            conf[clean_p][out["party"]] += 1
            if clean_p == "State":
                m["state_n"] += 1
                m["state_caught"] += out["party"] == "State"
                if d["dept"]:
                    m["dept_n"] += 1
                    m["dept_ok"] += out["department"] == d["dept"]
                    if not out["needs_review"]:
                        m["dept_auto_n"] += 1
                        m["dept_auto_ok"] += out["department"] == d["dept"]
            m["review"] += out["needs_review"]
            if not out["needs_review"]:
                m["auto_n"] += 1
                ok = out["party"] == clean_p and (clean_p != "State" or not d["dept"] or out["department"] == d["dept"])
                m["auto_ok"] += ok
        res = {
            "files": m["n"],
            "party_accuracy_vs_raw_labels": round(m["party_vs_raw"] / m["n"], 3),
            "party_accuracy_vs_audited_labels": round(m["party_vs_audited"] / m["n"], 3),
            "state_cases_caught (recall)": round(m["state_caught"] / max(1, m["state_n"]), 3),
            "department_accuracy_on_state_cases": round(m["dept_ok"] / max(1, m["dept_n"]), 3),
            "sent_to_review": round(m["review"] / m["n"], 3),
            "accuracy_when_not_flagged": round(m["auto_ok"] / max(1, m["auto_n"]), 3),
            "party_confusion (audited -> predicted)": {k: dict(v) for k, v in conf.items()},
        }
        return res

    files = sorted(docs)
    # tune the rule/model blend with 5-fold cross-validation
    best = None
    fold_models = {k: train([f for f in files if bucket(f) != k]) for k in range(5)}
    for rw in (0.0, 0.3, 0.5):
        for nw in (0.3, 0.5, 0.7, 0.8, 0.9):
            accs = []
            for k in range(5):
                te = [f for f in files if bucket(f) == k]
                model = dict(fold_models[k], rule_weight=rw, named_weight=nw)
                accs.append(evaluate(Classifier(model), te)["department_accuracy_on_state_cases"])
            mean = sum(accs) / len(accs)
            print("rule_weight %.1f named_weight %.1f  dept accuracy (5-fold) %.3f" % (rw, nw, mean))
            if best is None or mean > best[2] + 1e-9:
                best = (rw, nw, mean)
    rw, nw = best[0], best[1]

    # final held-out report on fold 0, then train on everything
    tr = [f for f in files if bucket(f) != 0]
    te = [f for f in files if bucket(f) == 0]
    model = train(tr)
    model["rule_weight"], model["named_weight"] = rw, nw
    held = evaluate(Classifier(model), te)
    rules_only = evaluate(Classifier({"rule_weight": 1.0, "named_weight": 1.0}), te)
    print(json.dumps({"held_out": held, "rules_only": rules_only}, indent=2))

    final = train(files)
    final["rule_weight"], final["named_weight"] = rw, nw
    final["version"] = "nb+rules-%s" % TODAY
    os.makedirs("model", exist_ok=True)
    json.dump(final, open("model/model.json", "w"))
    json.dump({"rule_weight": rw, "named_weight": nw, "held_out_fold0": held, "rules_only_fold0": rules_only,
               "label_audit_rows": len(audit), "contradicted_party_by_labeller": dict(wrong_party)},
              open("reports/metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main(*sys.argv[1:3])
