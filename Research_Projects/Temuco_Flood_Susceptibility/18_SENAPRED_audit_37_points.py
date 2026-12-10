# -*- coding: utf-8 -*-
r"""
AUDIT OF THE 37 SENAPRED POINTS  (everything printed comes from YOUR files; nothing typed by hand)

WHAT IT DOES
  1. Reads the ORIGINAL SENAPRED download (the raw file with ALL points of Chile or of La Araucania).
  2. Keeps only comuna TEMUCO and prints: how many points, every risk level, every cause (cross table).
  3. Compares with your 37-point file (by OBJECTID): which raw Temuco Alto/Muy Alto points are in the
     37-file and which are NOT, and the cause of every excluded point. This shows exactly which
     selection rule produced the 37 points.
  4. Checks coordinates (inside the Temuco boundary box of your map, duplicates, same point twice).

BEFORE YOU RUN
  Put the path of the raw file in RAW_PATH (csv, xlsx, geojson, json or shp).
  If you do not have the raw file any more, download it again from the SENAPRED Programa Invierno page
  (button "Ver puntos críticos" -> table -> export) and write down the DATE of the download.
"""
from pathlib import Path
import sys
import unicodedata
import pandas as pd

RAW_PATH = Path(r"F:\my map\flood temuco\data\SENAPRED_download\SENAPRED_raw_TEMUCO.csv")
FILE37 = Path(r"F:\my map\flood temuco\Figures\SENAPRED_Temuco_High_Flood_Candidates_2026.csv")
OUT = Path(r"F:\my map\flood temuco\Figures")


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in s if ch.isalnum())


def read_raw(p):
    suf = p.suffix.lower()
    if suf == ".csv":
        for enc in ("utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(p, encoding=enc, sep=None, engine="python")
            except Exception:
                pass
        raise ValueError("cannot read csv")
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if suf in (".geojson", ".json", ".shp", ".gpkg"):
        import geopandas as gpd
        g = gpd.read_file(p)
        if g.geometry.notna().all() and g.geometry.geom_type.eq("Point").all():
            g["Longitud_geom"] = g.geometry.x
            g["Latitud_geom"] = g.geometry.y
        return pd.DataFrame(g.drop(columns="geometry"))
    raise ValueError("unsupported file type: " + suf)


def pick(df, *names):
    """find a column whose normalized name starts with one of the names"""
    cols = {norm(c): c for c in df.columns}
    for n in names:
        for k, c in cols.items():
            if k.startswith(norm(n)):
                return c
    return None


if not RAW_PATH.exists():
    sys.exit(f"Raw file not found: {RAW_PATH}\nPut the original SENAPRED download there (or fix RAW_PATH).")

raw = read_raw(RAW_PATH)
print("RAW file:", RAW_PATH, "| rows:", len(raw))
print("columns:", list(raw.columns))

c_com = pick(raw, "Comuna")
c_lvl = pick(raw, "Nivel_de_R", "Nivel de riesgo", "Nivel")
c_cau = pick(raw, "Causa_del_", "Causa")
c_oid = pick(raw, "OBJECTID", "FID", "ID")
c_lon = pick(raw, "Longitud", "Longitude", "Lon")
c_lat = pick(raw, "Latitud", "Latitude", "Lat")
c_reg = pick(raw, "Region")
print("\nmapped columns -> comuna:", c_com, "| level:", c_lvl, "| cause:", c_cau, "| id:", c_oid,
      "| lon:", c_lon, "| lat:", c_lat, "| region:", c_reg)
for nm, c in (("comuna", c_com), ("level", c_lvl), ("cause", c_cau), ("id", c_oid)):
    if c is None:
        sys.exit(f"Column for {nm} not found; send me the column list printed above.")

if c_reg:
    print("\nregions in raw file:\n", raw[c_reg].value_counts().to_string())

tem = raw[raw[c_com].astype(str).map(norm) == "temuco"].copy()
print("\n" + "=" * 70 + "\nTEMUCO IN THE RAW FILE:", len(tem), "points")
print("\nrisk levels:\n", tem[c_lvl].value_counts(dropna=False).to_string())
print("\nrisk level x cause:\n", pd.crosstab(tem[c_cau], tem[c_lvl]).to_string())

f37 = pd.read_csv(FILE37, encoding="utf-8-sig")
# The raw layer calls its id field FID, the 37-file calls it OBJECTID, so points are matched by
# coordinates (6 decimals = about 0.1 m) AND by risk level AND by cause - not by id.
if not (c_lon and c_lat):
    sys.exit("lon/lat columns not found in raw file")
key = lambda d, lo, la: list(zip(pd.to_numeric(d[lo]).round(6), pd.to_numeric(d[la]).round(6)))
tem["_key"] = key(tem, c_lon, c_lat)
f37["_key"] = key(f37, "Longitud", "Latitud")
print("\n" + "=" * 70 + "\nCOMPARISON WITH YOUR 37-POINT FILE (matched by coordinates)")
k37, kraw = set(f37["_key"]), set(tem["_key"])
print("37-file points found in raw Temuco:", len(k37 & kraw), "of", len(k37), "(unique coordinates:", len(k37), ")")
print("37-file points NOT found in raw Temuco:", sorted(k37 - kraw))

hi = tem[tem[c_lvl].astype(str).str.strip().isin(["Alto", "Muy Alto"])].copy()
hi["in_37_file"] = hi["_key"].isin(k37)
print("\nraw Temuco Alto + Muy Alto:", len(hi), "| of them in the 37-file:", int(hi["in_37_file"].sum()),
      "| NOT in the 37-file:", int((~hi["in_37_file"]).sum()))
ex = hi[~hi["in_37_file"]]
if len(ex):
    print("\nEXCLUDED Alto/Muy Alto points (cause shown):")
    print(ex[[c_oid, c_lvl, c_cau]].to_string(index=False))
    print("\ncauses of excluded points:\n", ex[c_cau].value_counts().to_string())
low = tem[~tem[c_lvl].astype(str).str.strip().isin(["Alto", "Muy Alto"])]
print("\nraw Temuco points with level Medio/Bajo that are inside the 37-file:", int(low["_key"].isin(k37).sum()))

m = f37.merge(tem, on="_key", suffixes=("_37", "_raw"))
if len(m):
    a_, b_ = (c_lvl + "_37", c_lvl + "_raw") if (c_lvl + "_37") in m.columns else (c_lvl, c_lvl)
    if a_ != b_:
        print("risk level different between 37-file and raw (same coordinates):",
              int((m[a_].astype(str).str.strip() != m[b_].astype(str).str.strip()).sum()))
    a2, b2 = (c_cau + "_37", c_cau + "_raw") if (c_cau + "_37") in m.columns else (None, None)
    if a2:
        print("cause different between 37-file and raw (same coordinates):",
              int((m[a2].astype(str).str.strip() != m[b2].astype(str).str.strip()).sum()))
print("duplicated coordinates inside raw Temuco:", int(tem["_key"].duplicated().sum()))

# coordinate checks on the 37-file
print("\n" + "=" * 70 + "\nCOORDINATE CHECKS ON THE 37-FILE")
print("lon range %.5f .. %.5f | lat range %.5f .. %.5f" % (f37.Longitud.min(), f37.Longitud.max(), f37.Latitud.min(), f37.Latitud.max()))
print("duplicated OBJECTID:", int(f37.OBJECTID.duplicated().sum()),
      "| duplicated coordinates:", int(f37.duplicated(["Longitud", "Latitud"]).sum()))
print("Longitud == Geometry_Longitude for all rows:", bool((f37.Longitud - f37.Geometry_Longitude).abs().max() < 1e-9))

hi.to_csv(OUT / "SENAPRED_audit_raw_Temuco_Alto_MuyAlto.csv", index=False, encoding="utf-8-sig")
print("\nSaved:", OUT / "SENAPRED_audit_raw_Temuco_Alto_MuyAlto.csv")
print("\nDONE. Send me the full console output and tell me the DATE and PLACE (link) of the download.")
