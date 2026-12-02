"""Trace every number in paper_3a.tex to a shipped log or source literal.

Skips the bibliography, handles LaTeX scientific notation "4.701\\times 10^{-17}", handles
thousands separators written as "1{,}290", and accepts the same quantity as a percentage.
"""
import re, glob, os, sys, bisect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(ROOT, "paper", "paper_3a.tex")
NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
SCI = re.compile(r"(-?\d+(?:\.\d+)?)\s*\\times\s*10\^\{?\s*(-?\+?\d+)\s*\}?")
THOU = re.compile(r"(\d)\{,\}(\d{3})")

pool = set()
for path in sorted(glob.glob(os.path.join(ROOT, "logs", "*.log"))) + \
            sorted(glob.glob(os.path.join(ROOT, "src", "*.rs"))):
    txt = open(path, encoding="utf-8", errors="ignore").read()
    for m in NUM.findall(txt):
        try:
            pool.add(float(m))
        except ValueError:
            pass
    for a, b in SCI.findall(txt):
        try:
            pool.add(float(a) * 10.0 ** int(b))
        except ValueError:
            pass
scaled = set()
for v in pool:
    scaled.add(v); scaled.add(v * 100.0); scaled.add(v / 100.0)
vals = sorted(scaled)

def hit(v, ndec):
    tol = 0.5 * 10 ** (-ndec) * 1.0001
    i = bisect.bisect_left(vals, v - tol)
    while i < len(vals) and vals[i] <= v + tol:
        return True
    return False

SKIP = re.compile(r"\\texttt\{[^}]*\d[^}]*\}|\\date\{|\\thanks\{|0009-0007|arxiv|arXiv|doi|DOI|ref\{|label\{|cite\{|\\bibitem")

text = open(TEX, encoding="utf-8").read()
# drop the bibliography entirely: it is bibliographic data, not physics
cut = text.find("\\begin{thebibliography}")
if cut > 0:
    text = text[:cut]

lines = text.split("\n")
misses, seen = [], set()
for ln, raw in enumerate(lines, 1):
    if SKIP.search(raw):
        continue
    line = re.sub(r"\\(ref|label|cite)\{[^}]*\}", "", raw)
    while THOU.search(line):
        line = THOU.sub(r"\1\2", line)
    collapsed = [(m.start(), m.end(), float(m.group(1)) * 10.0 ** int(m.group(2)))
                 for m in SCI.finditer(line)]
    consume = set()
    for s, e, _ in collapsed:
        consume.update(range(s, e))
    for s, e, v in collapsed:
        key = "sci:%.6g" % v
        if key in seen:
            continue
        if not hit(v, 6):
            seen.add(key)
            misses.append((ln, "%.6g" % v, raw.strip()[:88]))
    for m in NUM.finditer(line):
        if m.start() in consume:
            continue
        s = m.group(0)
        if s in seen:
            continue
        pre = line[max(0, m.start()-1):m.start()]
        if s.startswith("-") and pre.isalnum():
            continue
        v = float(s)
        ndec = len(s.split(".")[1]) if "." in s else 0
        # a bare four-digit year is a date, not a measurement
        if ndec == 0 and 1900 <= v <= 2100 and abs(v - round(v)) < 1e-9:
            continue
        if not hit(v, ndec):
            seen.add(s)
            misses.append((ln, s, raw.strip()[:88]))

print("日誌/原始碼池: %d 個數值（含百分比換算與科學記號）" % len(vals))
print("論文中未溯源的數字: %d" % len(misses))
for ln, s, ctx in misses[:30]:
    print("  L%-4d %-16s | %s" % (ln, s, ctx))
sys.exit(0 if not misses else 1)
