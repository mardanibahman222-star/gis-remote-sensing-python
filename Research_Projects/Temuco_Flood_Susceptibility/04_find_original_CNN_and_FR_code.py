# -*- coding: utf-8 -*-
r"""
TEMUCO - FIND THE ORIGINAL CNN TRAINING CODE AND THE ORIGINAL FR MAP CODE ON YOUR COMPUTER
Standard library only (no install). It looks in places where the code can still be hiding:
  1. every .py .ipynb .txt .md .js .r .docx .html under the folders in ROOTS
  2. VS Code LOCAL HISTORY  (%APPDATA%\Code\User\History): VS Code keeps old copies of every file you saved,
     so a script that you overwrote (for example food.py) can still be there
  3. the PowerShell history (which scripts you ran) and Jupyter checkpoints
  4. saved models  (*.keras *.h5 *.pt *.pth *.pkl *.joblib *.onnx) - a saved CNN contains the exact architecture
  5. compiled copies (*.pyc) whose names show which scripts existed
It prints a short list and writes the full report to  F:\my map\flood temuco\Figures\code_search_report.txt
Run time: 1-10 minutes.  Nothing is changed or deleted.
"""
import os, re, sys, time, zipfile, datetime
from pathlib import Path

UP = Path(os.environ.get("USERPROFILE", "."))
ROOTS = [Path(p) for p in sys.argv[1:]] or [Path(r"F:\my map"), Path(r"D:\pyrhon"), UP / "Documents", UP / "Desktop", UP / "Downloads"]
APPDATA = Path(os.environ.get("APPDATA", ""))
EXTRA = [APPDATA / "Code" / "User" / "History", APPDATA / "Microsoft" / "Windows" / "PowerShell" / "PSReadLine"]
OUT = Path(r"F:\my map\flood temuco\Figures");
try: OUT.mkdir(parents=True, exist_ok=True)
except Exception: OUT = Path.cwd()
REPORT = OUT / "code_search_report.txt"

TEXT_EXT = {".py", ".ipynb", ".txt", ".md", ".js", ".r", ".docx", ".html", ".json", ".log", ".csv_note", ""}
SKIP_DIRS = {"site-packages", "node_modules", ".git", "$recycle.bin", "windows", "program files", "__pycache__x"}
MODEL_EXT = {".keras", ".h5", ".hdf5", ".pt", ".pth", ".pkl", ".joblib", ".onnx", ".pb", ".ckpt"}
CNN_KEYS = re.compile(r"Conv1D|Conv1d|Conv2D|Conv2d|keras|torch\.nn|nn\.Sequential|tensorflow|MaxPool|GlobalAveragePooling|model\.fit|EarlyStopping|\bCNN\b", re.I)
FR_KEYS = re.compile(r"Frequency[ _]?Ratio|frequency_ratio|np\.digitize|pd\.cut|pd\.qcut|reclass|FR_map|FR_sum|\bFR\b.*(sum|weight)|floor\(", re.I)
WRITE_KEYS = re.compile(r"rasterio\.open\(.*['\"]w['\"]|\.tif|\.to_raster|WriteArray|CNN_.*(map|prob)|Flood_?Susceptibility", re.I)

def read_text(p):
    try:
        if p.stat().st_size > 6_000_000: return None
        if p.suffix.lower() == ".docx":
            with zipfile.ZipFile(p) as z:
                xml = z.read("word/document.xml").decode("utf8", "ignore")
            xml = re.sub(r"</w:p>", "\n", xml)
            return re.sub(r"<[^>]+>", "", xml)
        raw = p.read_bytes()
        if b"\x00" in raw[:2000]: return None
        for enc in ("utf-8", "utf-16", "cp1252"):
            try: return raw.decode(enc)
            except Exception: pass
    except Exception:
        return None

def walk(root):
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d.lower() not in SKIP_DIRS]
        for f in fn: yield Path(dp) / f

hits, models, pycs, seen = [], [], [], set()
t0 = time.time()
for root in ROOTS + EXTRA:
    if not root.exists():
        print("folder not found (skipped):", root); continue
    print("scanning:", root)
    for p in walk(root):
        if p in seen: continue
        seen.add(p)
        ext = p.suffix.lower()
        if ext in MODEL_EXT: models.append(p); continue
        if ext == ".pyc": pycs.append(p); continue
        in_hist = "History" in p.parts
        if ext not in TEXT_EXT and not in_hist: continue
        t = read_text(p)
        if not t: continue
        c = len(CNN_KEYS.findall(t)); f = len(FR_KEYS.findall(t)); w = len(WRITE_KEYS.findall(t))
        if c >= 3 or f >= 3:
            lines = [l.strip()[:150] for l in t.splitlines() if CNN_KEYS.search(l) or FR_KEYS.search(l) or WRITE_KEYS.search(l)][:12]
            hits.append((c, f, w, p, datetime.datetime.fromtimestamp(p.stat().st_mtime), len(t), lines))
print("scan time %.0f s, files read: %d" % (time.time() - t0, len(seen)))

def kind(h):
    return ("CNN+FR" if h[0] >= 3 and h[1] >= 3 else "CNN" if h[0] >= 3 else "FR")
hits.sort(key=lambda h: (-(h[0] >= 3 and h[1] >= 3), -(h[0] + h[1]), h[4]))
with open(REPORT, "w", encoding="utf-8") as r:
    r.write("FILES WITH CNN / FR CODE KEYWORDS\n")
    for h in hits:
        r.write(f"\n[{kind(h)}] {h[3]}  modified {h[4]:%Y-%m-%d %H:%M}  chars {h[5]}  CNNkeys {h[0]} FRkeys {h[1]} writekeys {h[2]}\n")
        for l in h[6]: r.write("     " + l + "\n")
    r.write("\n\nSAVED MODELS\n"); [r.write(f"{m}  {datetime.datetime.fromtimestamp(m.stat().st_mtime):%Y-%m-%d %H:%M}  {m.stat().st_size} bytes\n") for m in models]
    r.write("\n\nPYC FILES\n"); [r.write(f"{m}\n") for m in pycs]
print("\n" + "=" * 70 + "\nTOP FILES (full list in the report)")
for h in hits[:25]:
    print(f"[{kind(h):6s}] {h[4]:%Y-%m-%d %H:%M}  CNN={h[0]:3d} FR={h[1]:3d}  {h[3]}")
print("\nSAVED MODELS:", len(models)); [print("  ", m) for m in models[:20]]
print("PYC FILES:", len(pycs)); [print("  ", m.name) for m in pycs[:15]]
ps = APPDATA / "Microsoft" / "Windows" / "PowerShell" / "PSReadLine" / "ConsoleHost_history.txt"
if ps.exists():
    ln = [l.strip() for l in ps.read_text(errors="ignore").splitlines() if re.search(r"\.py", l)]
    print("\nlast python commands in PowerShell history:"); [print("  ", l[:160]) for l in ln[-25:]]
print("\nReport written to:", REPORT, "\nDONE. Send me the console output AND the report file.")
