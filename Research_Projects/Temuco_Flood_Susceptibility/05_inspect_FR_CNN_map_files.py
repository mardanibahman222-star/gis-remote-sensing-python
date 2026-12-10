# -*- coding: utf-8 -*-
r"""
TEMUCO - WHERE DID THE REAL FR AND CNN MAPS COME FROM?  (nothing is changed)
The code that wrote Temuco_Flood_Susceptibility_FR.tif and _CNN.tif was not found in the files you sent.
This script reads everything the files themselves and their folder can tell:
  * file dates (created / modified), size
  * GeoTIFF tags and band description (a program often writes its name and settings there)
  * value range, data type, nodata
  * all other files in ML_Results with dates, to see what was made on the same day (for example a
    model file, a notebook, a csv with training history)
Output: printed + F:\my map\flood temuco\Figures\FR_CNN_map_file_inspection.txt
"""
import datetime, sys
from pathlib import Path
import numpy as np
ML = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\my map\flood temuco\data\ML_Results")
OUT = Path(r"F:\my map\flood temuco\Figures")
try: OUT.mkdir(parents=True, exist_ok=True)
except Exception: OUT = Path.cwd()
lines = []
def p(s=""):
    print(s); lines.append(str(s))
def ts(t): return datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")
import rasterio
for name in ("FR", "CNN", "RF", "XGBoost"):
    f = ML / f"Temuco_Flood_Susceptibility_{name}.tif"
    p("=" * 70); p(f.name)
    if not f.exists(): p("  not found"); continue
    st = f.stat(); p(f"  created {ts(st.st_ctime)} | modified {ts(st.st_mtime)} | {st.st_size/1e6:.1f} MB")
    with rasterio.open(f) as s:
        a = s.read(1).astype("float64"); ok = np.isfinite(a)
        p(f"  size {s.width}x{s.height} | dtype {s.dtypes[0]} | nodata {s.nodata} | crs {s.crs} | bands {s.count}")
        p(f"  value range {np.nanmin(a[ok]):.6f} .. {np.nanmax(a[ok]):.6f} | distinct values {len(np.unique(np.round(a[ok][:2_000_000], 6)))} (first 2M pixels)")
        p(f"  band description: {s.descriptions}")
        p(f"  file tags: {s.tags()}")
        p(f"  band tags: {s.tags(1)}")
        for dom in ("IMAGE_STRUCTURE", "TIFF", "xml:XMP"):
            try:
                t = s.tags(ns=dom)
                if t: p(f"  tags[{dom}]: {t}")
            except Exception: pass
p("=" * 70); p("ALL FILES IN " + str(ML) + " (sorted by modified time)")
for f in sorted([x for x in ML.iterdir() if x.is_file()], key=lambda x: x.stat().st_mtime):
    p(f"  {ts(f.stat().st_mtime)}  {f.stat().st_size/1e6:9.2f} MB  {f.name}")
(OUT / "FR_CNN_map_file_inspection.txt").write_text("\n".join(lines), encoding="utf-8")
p("\nDONE. Send me the console output.")
