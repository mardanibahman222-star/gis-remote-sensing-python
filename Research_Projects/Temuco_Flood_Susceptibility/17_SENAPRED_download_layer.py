# -*- coding: utf-8 -*-
r"""
DOWNLOAD THE SENAPRED LAYER  Puntos_Criticos_INV_2026  (15,799 records on the server, found by script 19)

Layer:  https://services5.arcgis.com/i7S5PSnIJAUcWvSE/arcgis/rest/services/compilado_INV_2026/FeatureServer/0
Script 19 failed only because it sorted by a field called OBJECTID; this layer names its id field
differently. This script reads the real id field name from the layer itself, gets all ids, and
downloads the records in chunks of ids (no sorting needed).

Outputs in F:\my map\flood temuco\data\SENAPRED_download\
  SENAPRED_Puntos_Criticos_INV_2026_ALL.csv      all records of Chile
  SENAPRED_raw_TEMUCO.csv                        only comuna TEMUCO (all risk levels, all causes)
  SENAPRED_layer_info.json                       layer description exactly as the server gave it
  download_log2.txt                              URL, date/time, counts, field names
"""
import json
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

LAYER = "https://services5.arcgis.com/i7S5PSnIJAUcWvSE/arcgis/rest/services/compilado_INV_2026/FeatureServer/0"
OUT = Path(r"F:\my map\flood temuco\data\SENAPRED_download")
OUT.mkdir(parents=True, exist_ok=True)
S = requests.Session()
S.headers["User-Agent"] = "Mozilla/5.0 (research script)"
LOG = []


def log(m):
    print(m)
    LOG.append(str(m))


def jget(url, post=False, **params):
    params.setdefault("f", "json")
    r = S.post(url, data=params, timeout=120) if post else S.get(url, params=params, timeout=120)
    r.raise_for_status()
    j = r.json()
    if isinstance(j, dict) and "error" in j:
        raise RuntimeError(f"ArcGIS error: {j['error']}")
    return j


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in s if ch.isalnum())


t0 = datetime.now()
log("DOWNLOAD STARTED " + t0.strftime("%Y-%m-%d %H:%M:%S"))
log("layer: " + LAYER)
meta = jget(LAYER)
(OUT / "SENAPRED_layer_info.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
oid = meta.get("objectIdField") or next((f["name"] for f in meta["fields"] if f["type"] == "esriFieldTypeOID"), None)
log(f"name: {meta.get('name')} | geometry: {meta.get('geometryType')} | id field: {oid} | maxRecordCount: {meta.get('maxRecordCount')}")
log("last edit (server): " + (datetime.fromtimestamp(meta["editingInfo"]["lastEditDate"] / 1000).strftime("%Y-%m-%d %H:%M")
                              if meta.get("editingInfo", {}).get("lastEditDate") else "not given"))
log("description: " + str(meta.get("description"))[:400])
log("copyright: " + str(meta.get("copyrightText"))[:400])
log("fields: " + ", ".join(f["name"] for f in meta["fields"]))

ids = sorted(jget(LAYER + "/query", where="1=1", returnIdsOnly="true")["objectIds"])
log(f"ids on server: {len(ids)}")

rows = []
CH = 500
for i in range(0, len(ids), CH):
    chunk = ids[i:i + CH]
    j = jget(LAYER + "/query", post=True, objectIds=",".join(map(str, chunk)), outFields="*",
             outSR=4326, returnGeometry="true")
    for ft in j.get("features", []):
        r = dict(ft["attributes"])
        g = ft.get("geometry") or {}
        r["Geometry_Longitude"], r["Geometry_Latitude"] = g.get("x"), g.get("y")
        rows.append(r)
    print(f"   downloaded {len(rows)}/{len(ids)}")
    time.sleep(0.3)

df = pd.DataFrame(rows)
log(f"downloaded rows: {len(df)} (server ids: {len(ids)}) -> must be equal: {len(df) == len(ids)}")
df.to_csv(OUT / "SENAPRED_Puntos_Criticos_INV_2026_ALL.csv", index=False, encoding="utf-8-sig")

col = next((c for c in df.columns if norm(c).startswith("comuna")), None)
log("comuna column: " + str(col))
tem = df[df[col].astype(str).map(norm) == "temuco"].copy()
tem.to_csv(OUT / "SENAPRED_raw_TEMUCO.csv", index=False, encoding="utf-8-sig")
log(f"TEMUCO rows: {len(tem)}")
for c in df.columns:
    if norm(c).startswith(("niveldeR".lower(), "nivel")):
        log(f"\n{c} in Temuco:\n{tem[c].value_counts(dropna=False).to_string()}")
    if norm(c).startswith("causa"):
        log(f"\n{c} in Temuco:\n{tem[c].value_counts(dropna=False).to_string()}")
log("\nDOWNLOAD FINISHED " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
(OUT / "download_log2.txt").write_text("\n".join(LOG), encoding="utf-8")
log("saved log: " + str(OUT / "download_log2.txt"))
log("Next: in script 18 set RAW_PATH = F:\\my map\\flood temuco\\data\\SENAPRED_download\\SENAPRED_raw_TEMUCO.csv and run it.")
