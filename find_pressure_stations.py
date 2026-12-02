#!/usr/bin/env python3
"""Find stations with barometric pressure near the project's USGS gages.

Run retrieve_data.py first (it writes data/raw/usgs_sites.csv and caches the
GHCN-Daily inventory). Two sources are checked:
  1. GHCN-Daily inventory: any pressure-like element codes.
  2. NOAA ISD station history: stations active over the study period (ISD
     reports sea-level pressure hourly at airports; aggregate to daily yourself).
"""

from __future__ import annotations

import argparse
import csv
import io
from collections import Counter
from datetime import date
from pathlib import Path

from retrieve_data import GHCN, cached, distance_km, ghcn_stations

ISD_HISTORY = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
PRESSURE_ELEMENTS = {"ASLP", "ASTP", "PRES", "SLP", "STP"}


def read_sites(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [{"name": r["site_name"], "lat": float(r["latitude"]),
                 "lon": float(r["longitude"])} for r in csv.DictReader(stream)]


def ghcn_pressure(inventory: bytes, stations: dict, sites: list[dict], radius: float):
    elements = Counter()
    hits = []
    for line in inventory.decode("ascii", errors="replace").splitlines():
        element = line[31:35].strip()
        elements[element] += 1
        if element not in PRESSURE_ELEMENTS:
            continue
        sid = line[:11].strip()
        if sid not in stations:
            continue
        st = stations[sid]
        for site in sites:
            km = distance_km(site["lat"], site["lon"], st["latitude"], st["longitude"])
            if km <= radius:
                hits.append((site["name"], round(km, 1), sid, st["station_name"],
                             element, line[36:40], line[41:45]))
    return elements, hits


def isd_stations(raw: bytes, sites: list[dict], radius: float, start: date, end: date):
    hits = []
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        try:
            lat, lon = float(row["LAT"]), float(row["LON"])
            begin, last = row["BEGIN"], row["END"]
        except (ValueError, KeyError):
            continue
        # Require activity spanning the study window (YYYYMMDD strings compare fine).
        if begin > start.strftime("%Y%m%d") or last < end.strftime("%Y%m%d"):
            continue
        for site in sites:
            km = distance_km(site["lat"], site["lon"], lat, lon)
            if km <= radius:
                hits.append((site["name"], round(km, 1), f"{row['USAF']}-{row['WBAN']}",
                             row["STATION NAME"].strip(), row["ICAO"], begin, last))
    return sorted(hits)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    p.add_argument("--radius-km", type=float, default=100)
    p.add_argument("--start", default="2005-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    raw_dir = args.data_dir / "raw"
    sites = read_sites(raw_dir / "usgs_sites.csv")

    stations = {s["station_id"]: s for s in ghcn_stations(cached(
        raw_dir / "noaa" / "ghcnd-stations.txt", f"{GHCN}/ghcnd-stations.txt", args.refresh))}
    inventory = cached(raw_dir / "noaa" / "ghcnd-inventory.txt",
                       f"{GHCN}/ghcnd-inventory.txt", args.refresh)
    elements, hits = ghcn_pressure(inventory, stations, sites, args.radius_km)

    print("== GHCN-Daily ==")
    found = {e: n for e, n in elements.items() if e in PRESSURE_ELEMENTS}
    print(f"Pressure-like element codes in inventory: {found or 'none'}")
    for h in sorted(hits):
        print("  {} | {} km | {} {} | {} {}-{}".format(*h))

    print(f"\n== ISD (active {start} to {end}, within {args.radius_km:g} km) ==")
    isd = isd_stations(cached(raw_dir / "noaa" / "isd-history.csv", ISD_HISTORY, args.refresh),
                       sites, args.radius_km, start, end)
    for h in isd:
        print("  {} | {} km | {} | {} | {} | {}-{}".format(*h))
    if not isd:
        print("  none found; try a larger --radius-km")


if __name__ == "__main__":
    main()