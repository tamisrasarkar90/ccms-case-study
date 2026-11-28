---
title: CCMS Petition Triage
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# CCMS petition triage: prototype

This prototype reads a High Court petition PDF and says whether the **State**, the **Central** Government or a **Private** party must answer it. For State cases it also names the **one department** from `departments.csv` that files the counter affidavit. Each answer comes with a confidence score, the text it relied on, and a `needs_review` flag.

* Web page: `/`. An officer uploads a PDF and reads the answer.
* API: `POST /api/classify` with form field `file` (the PDF). Response:

```json
{
  "party": "State",
  "department": "Housing and Urban Development",
  "confidence": 0.96,
  "needs_review": false,
  "evidence": "Respondent: The State of Tamil Nadu, rep. by its Principal Secretary to Government, Housing and Urban Development Department, ...\nPrayer: regularise the unapproved plot purchased by the petitioner",
  "reason": "State respondent(s) listed; Housing and Urban Development owns the subject."
}
```

Add `?detail=true` to also get each respondent and how it was read.

## Where the documents go

They go nowhere. The PDF is read **in memory** on this server, classified in about 20 ms, and discarded. It is never written to disk, and **no outside AI service is called**. The logs keep only a SHA-256 prefix of the file and the verdict. The whole model is plain Python: [pypdf](https://github.com/py-pdf/pypdf) reads the text, readable rules handle the respondents, and a small Naive Bayes model trained on `labels.csv` (≈290 KB JSON in `model/`) picks the department. It is open source, needs no GPU and no API key, and can run on a Government server with no internet access.

## How it works

1. **Read the full cause title, not the short one.** Page 1 of every petition has a short title ("The State of Tamil Nadu", "Union of India and 2 others") that hides the department. Page 2 lists every respondent with designation and office. We parse page 2 and the prayer (the relief asked for).
2. **Type each respondent** with rules in `ccms/knowledge.py`: State, Central or Private, plus the department each one points to. Examples: Tahsildar → Revenue, Sub Registrar → Commercial Taxes and Registration, TASMAC → Home, Prohibition and Excise. The rules know the look-alikes: *Tamil Nadu Mercantile Bank* and *Tamil Nadu Hotels Association* are private, and *Central University of Tamil Nadu* is Central.
3. **Decide the party.** If any State authority is a respondent, the State must answer, even when a private party is listed first. If there are only Union bodies, the answer is Central. If there are only persons or firms, it is Private. When Union *and* State are both respondents, the prayer decides, the answer leans to State (a missed State case is the expensive mistake), and the case is **always** sent for review.
4. **Pick the department.** A department written out in the cause title ("…, Energy Department, Fort St. George") counts for 50%. The other 50%, or all of it when no department is named, comes from a Naive Bayes model over respondents and prayer, so that "District Collector + close the liquor shop" goes to Home rather than Revenue. Weights were tuned by 5-fold cross-validation.
5. **Flag for a person** when confidence is below 0.75, when both governments are parties, when the respondents and the subject disagree, when a private body has a government-sounding name we don't know, or when the PDF has no text layer or no cause title.

## What the data showed (and what changed because of it)

| Finding | Count | What we did |
|---|---|---|
| Department names not in `departments.csv` ("Revenue", "Industries", "Personnel and Administrative Reforms", "Social Welfare and Nutritious Meal Programme", …) | 43 | Mapped to current names. The API can only return names exactly as in `departments.csv`. |
| Party label contradicts the respondents: Railways, Passport, LIC and Income Tax marked *Private*; State officers marked *Private* because a private person was listed first; "Tamil Nadu Mercantile Bank" marked *State* | 43 (30 from CELL-2) | Excluded from training. Listed in `reports/label_audit.csv` for the CCMS cell to fix. |
| Union of India added alongside State respondents: identical "noon-meal organiser salary" petitions labelled State in some rows and Central in others | 52 | Treated as a judgement call. Prayer decides, leans to State, always `needs_review`. |
| Labels dated after today (up to 15 Dec 2026) | 41 | Flagged as unreliable in the audit. |
| State cases with an empty department (`B99-*`) | 9 | Used for the party only. The prototype still finds the department from the text. |
| Four departments never appear in the labels (Law, MSME, Tamil Development and Information, Legislative Assembly Secretariat) | n/a | Covered by rules, since the model can't learn them. |
| File names leak the answer (`B90-` = Private, `B91-` = Central, `B03-` = Municipal Administration…) | all | Never used. The model only sees the PDF text. |
| `AUTO` labels (today's CCMS) are 100% "State" | 220 | Kept, but they are why the short-title approach misses cases. |

## Results (held-out 20% of petitions, never seen in training)

| | Rules only | Rules + model (deployed) |
|---|---|---|
| State cases caught (recall) | 100% | **100%** |
| Party accuracy vs corrected labels | 98.0% | **98.0%** (vs raw labels 95.8%; the gap is label errors) |
| Department accuracy on State cases | 89.2% | **96.4%** |
| Sent to a person | 9.4% | **8.1%** |
| Fully correct when not flagged | 94.2% | **98.6%** |

The 2% party "errors" are all mixed Union + State petitions labelled Central that we route to State **and flag**. Most remaining department misses are labels that contradict the petition: for example, a petition naming the Energy Department about an electricity connection, labelled Public Works.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app:app --port 7860            # open http://localhost:7860
pytest -q                              # API contract tests

# retrain from the data pack
python scripts/extract.py raw/ccms-ai-case-study/petitions data/texts.json
python scripts/train.py data/texts.json data/labels.csv
```

## Deploy

The same Dockerfile works on Hugging Face Spaces (Docker SDK, port 7860), Render, Railway or Fly (`$PORT` is respected). On Spaces, push this repo to a new Docker Space. The YAML header above configures it. `.github/workflows/keepalive.yml` pings `/health` every 6 hours so a free Space doesn't sleep. Set the repo variable `APP_URL`.

## Limits

* Built and tested on synthetic, typed petitions in one format. A scanned petition has no text layer and is sent for review, so production needs an OCR step (e.g. Tesseract, also local).
* Tamil-language petitions are not handled.
* Rules cover the bodies seen in the pack. New bodies fall back to the model and generic rules, and unknown government-sounding names are flagged.
