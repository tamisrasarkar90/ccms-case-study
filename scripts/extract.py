import sys, os, json
from pypdf import PdfReader
src, out = sys.argv[1], sys.argv[2]
res = {}
for f in sorted(os.listdir(src)):
    if not f.endswith('.pdf'): continue
    try:
        r = PdfReader(os.path.join(src, f))
        res[f] = {"pages": len(r.pages), "text": "\n".join((p.extract_text() or "") for p in r.pages)}
    except Exception as e:
        res[f] = {"pages": 0, "text": "", "error": str(e)}
json.dump(res, open(out, "w"))
print(len(res), sum(1 for v in res.values() if not v["text"].strip()), "empty")
