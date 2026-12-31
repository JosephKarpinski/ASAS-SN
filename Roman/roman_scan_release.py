#!/usr/bin/env python3
"""Find, summarise and download Roman L2 files from a repeated-scan release.

The older roman_fetch_match_v3.py handles one exposure per filter per detector.
A scan release is different: a mosaic of ~96 pointings, repeated many times, in
several filters.  This script (it does not change the old ones) does four jobs.

1. FIND which programs have new data (you need the program number):
     %run roman_scan_release.py --since 2026-12-24 --until 2026-12-28
   This lists every program with imaging exposures in those dates (darks are skipped),
   with its title, filters, number of files and times.  Older alternative, by number:
     %run roman_scan_release.py --probe 1050 1200

2. SUMMARISE one program: columns, filters, and every scan with times and sky extent:
     %run roman_scan_release.py --program 1234

3. PICK one scan (or all) near a position and write a manifest, no download:
     %run roman_scan_release.py --program 1234 --at 150.1 2.2 --radius 0.15 --scan 1 --manifest scan1.json --list

4. DOWNLOAD the same set (drop --list; the same command otherwise):
     %run roman_scan_release.py --program 1234 --at 150.1 2.2 --radius 0.15 --scan 1 --manifest scan1.json

Then make the picture exactly as before, e.g.
     %run roman_color_files_v17.py --manifest scan1.json --folder roman_data --red F158 --green F129 --blue F087 --bin 6 --out scan1.png

How scans are found: per filter, exposures are put in time order and a new scan
starts when the gap to the previous exposure is longer than --gap-min (default 30).
If MAST gives no usable time column, the visit number in the file name is used.
Use --scan 1 for the first scan, --scan 2 for the next, --scan all for everything.

Each file is about 200 MB.  A scan has ~96 x 18 files per filter, so ALWAYS choose
a small area (--at/--radius) and look at the --list output first.  The script
refuses more than --max-files (default 150) unless you add --yes.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

MB_PER_FILE = 200.0
IMAGING_BANDS = ["F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"]
TIME_NAMES = ["exposure_start_time", "date_obs", "visit_start_time", "exposure_start", "start_time", "t_min",
              "obs_date", "date", "datetime", "t_exptime_start"]


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sep_arcsec(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = (np.radians(np.asarray(v, float)) for v in (ra1, dec1, ra2, dec2))
    a = (np.sin((dec2 - dec1) / 2) ** 2
         + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2)
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))) * 3600


# --------------------------------------------------------------------------- MAST
def get_missions():
    from astroquery.mast import MastMissions
    return MastMissions(mission="roman_wfi")


def query_all(missions, page=5000, max_rows=200000, **criteria):
    """Every row for the criteria, in pages (MAST truncates one query at `page`)."""
    frames, offset = [], 0
    while offset < max_rows:
        try:
            t = missions.query_criteria(limit=page, offset=offset, **criteria)
        except TypeError:                       # older astroquery: no offset argument
            t = missions.query_criteria(limit=page, **criteria)
            frames.append(t.to_pandas())
            if len(t) >= page:
                print(f"WARNING: list cut off at {page} rows and this astroquery has no "
                      "'offset'; upgrade astroquery (pip install -U astroquery).")
            break
        df = t.to_pandas()
        frames.append(df)
        stamp(f"  rows {offset}-{offset + len(df)}")
        if len(df) < page:
            break
        offset += page
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def probe(missions, lo, hi):
    """Which program numbers in [lo, hi] have L2 data?  One quick query each."""
    found = []
    for p in range(lo, hi + 1):
        try:
            t = missions.query_criteria(program=p, product_type="l2", limit=1)
        except Exception as e:                  # a bad number should not stop the loop
            print(f"program {p}: error {type(e).__name__}")
            continue
        if len(t):
            r = t.to_pandas().iloc[0]
            when = next((str(r[c]) for c in TIME_NAMES if c in r.index), "")
            title = next((str(r[c]) for c in r.index if "title" in c.lower()), "")
            print(f"program {p}: has data, e.g. {r.get('fileSetName', '?')} "
                  f"{r.get('optical_element', '')} {when}  {title}")
            found.append(p)
    print(f"\nPrograms with L2 data in {lo}-{hi}: {found if found else 'none'}")
    return found


def recent(missions, since, until, bands=None, product_type="l2"):
    """Programs with imaging exposures between two dates (darks are skipped)."""
    until = until or time.strftime("%Y-%m-%d", time.gmtime())
    window = f"{since} 00:00:00..{until} 23:59:59"
    frames = []
    for band in (bands or IMAGING_BANDS):
        stamp(f"{band}: exposures starting {window} ...")
        try:
            df = query_all(missions, exposure_start_time=window, optical_element=band,
                           product_type=product_type)
        except Exception as e:
            print(f"  {band}: query failed ({type(e).__name__}: {e})")
            continue
        stamp(f"{band}: {len(df)} files")
        if len(df):
            frames.append(df)
    if not frames:
        print("No imaging files found in that window (try a wider --since/--until).")
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    ann = annotate(df)
    title = next((c for c in df.columns if "title" in c.lower()), None)
    cat = next((c for c in df.columns if c.lower() in ("program_category", "category")), None)
    print(f"\nColumns: {', '.join(df.columns[:30])}")
    print(f"\n{'program':>8} {'files':>6} {'pointings':>9} {'bands':22} {'first':19} {'last':19} "
          f"{'RA':>8} {'Dec':>8}  title")
    for prog, g in ann.groupby("program"):
        a = ann.loc[g.index]
        first = a.when.min().strftime("%Y-%m-%d %H:%M") if a.when.notna().any() else ""
        last = a.when.max().strftime("%Y-%m-%d %H:%M") if a.when.notna().any() else ""
        t = ""
        if title:
            t = str(df.loc[g.index, title].iloc[0]) if g.index[0] in df.index else ""
        c = str(df.loc[g.index, cat].iloc[0]) if cat and g.index[0] in df.index else ""
        print(f"{prog:>8} {len(g):>6} {g.pointing.nunique():>9} {','.join(sorted(g.band.unique())):22} "
              f"{first:19} {last:19} {g.ra.median():8.3f} {g.dec.median():8.3f}  {c} {t}")
    print("\nNext: %run roman_scan_release.py --program N --since SINCE --until UNTIL")
    return ann


# ---------------------------------------------------------------- structure
def split_name(name):
    """r0106001001001002001_0029_wfi14_f062 -> (visit key, exposure no., detector, band)."""
    m = re.match(r"(r\d{19})_(\d+)_wfi(\d+)_(f\d+\w*)", str(name), re.I)
    if not m:
        return None, None, None, None
    return m.group(1), int(m.group(2)), int(m.group(3)), m.group(4).upper()


def time_column(df):
    for c in TIME_NAMES:
        if c in df.columns:
            ts = pd.to_datetime(df[c], errors="coerce", utc=True)
            if ts.notna().mean() > 0.9:
                return c, ts
    for c in df.columns:                        # any other column that looks like a date
        if ("date" in c.lower() or c.lower().endswith("time")) and "exposure_time" not in c.lower():
            ts = pd.to_datetime(df[c], errors="coerce", utc=True)
            if ts.notna().mean() > 0.9:
                return c, ts
    return None, None


def annotate(df, gap_min=30.0):
    """Adds visit, expo, det, band, pointing, when, scan (1, 2, ... within each filter)."""
    parts = df["fileSetName"].map(split_name)
    df = df.copy()
    df["visit"] = [p[0] for p in parts]
    df["expo"] = [p[1] for p in parts]
    df["det"] = [p[2] for p in parts]
    df["band"] = [p[3] for p in parts]
    df = df[df.visit.notna()].copy()
    df["pointing"] = df.visit + "_" + df.expo.astype(int).astype(str).str.zfill(4)
    col, ts = time_column(df)
    df["when"] = ts.loc[df.index] if ts is not None else pd.NaT
    df.attrs["time_column"] = col
    df["scan"] = 0
    for band, g in df.groupby("band"):
        pts = g.groupby("pointing").agg(visit=("visit", "first"), expo=("expo", "first"),
                                        when=("when", "min")).reset_index()
        if col is not None:
            pts = pts.sort_values(["when", "pointing"])
            gap = pts["when"].diff().dt.total_seconds().div(60.0)
            pts["scan"] = (gap > gap_min).cumsum() + 1
        else:                                    # no times: one scan per visit number
            pts = pts.sort_values(["visit", "expo"])
            pts["scan"] = pts.visit.rank(method="dense").astype(int)
        df.loc[g.index, "scan"] = df.loc[g.index, "pointing"].map(
            dict(zip(pts.pointing, pts.scan))).to_numpy()
    return df


def summarise(df):
    print(f"\nColumns: {', '.join(df.columns[:25])}{' ...' if len(df.columns) > 25 else ''}")
    tc = df.attrs.get("time_column")
    print(f"Time column: {tc or 'none found (scans split by visit number)'}")
    print(f"{len(df)} L2 files, {df.pointing.nunique()} pointings, "
          f"bands {sorted(df.band.unique())}, detectors {df.det.nunique()}\n")
    print(f"{'band':5} {'scan':>4} {'pointings':>9} {'files':>6} {'start (UTC)':20} "
          f"{'hours':>6} {'RA range':>17} {'Dec range':>17}")
    for (band, scan), g in df.groupby(["band", "scan"]):
        hours = ""
        start = ""
        if g.when.notna().any():
            start = g.when.min().strftime("%Y-%m-%d %H:%M:%S")
            hours = f"{(g.when.max() - g.when.min()).total_seconds() / 3600:.2f}"
        print(f"{band:5} {scan:>4} {g.pointing.nunique():>9} {len(g):>6} {start:20} {hours:>6} "
              f"{g.ra.min():8.3f}-{g.ra.max():7.3f} {g.dec.min():8.3f}-{g.dec.max():7.3f}")
    print(f"\nField centre (median): RA {df.ra.median():.4f}, Dec {df.dec.median():.4f}")
    expo = df.exposure_time.dropna()
    if len(expo):
        print(f"Exposure time: median {expo.median():.0f} s")


def choose(df, at, radius_deg, scan, bands, detectors):
    """The files to use: right scan(s), filters, detectors, and near the position."""
    sel = df
    if bands:
        sel = sel[sel.band.isin(bands)]
    if detectors:
        sel = sel[sel.det.isin(detectors)]
    if scan != "all":
        sel = sel[sel.scan == int(scan)]
    if at is not None:
        d = sep_arcsec(at[0], at[1], sel.ra.to_numpy(), sel.dec.to_numpy())
        sel = sel[d < radius_deg * 3600]
    return sel.sort_values(["band", "pointing", "det"])


def write_manifest(sel, program, path, ref_band):
    bands = {b: sel[sel.band == b].fileSetName.drop_duplicates().tolist()
             for b in sorted(sel.band.unique())}
    data = {"program": program, "reference_band": ref_band if ref_band in bands else next(iter(bands)),
            "tol_arcsec": 60.0, "bands": bands}
    path.write_text(json.dumps(data, indent=1))
    stamp(f"Wrote manifest {path} ({sum(len(v) for v in bands.values())} files)")


def download(missions, names, folder):
    folder.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (folder / f"{n}_cal.asdf").exists()]
    stamp(f"{len(names) - len(todo)} already here, {len(todo)} to download")
    for i, name in enumerate(todo, 1):
        path = folder / f"{name}_cal.asdf"
        stamp(f"[{i}/{len(todo)}] {path.name}")
        try:
            status, message, url = missions.download_file(f"{name}/{path.name}", local_path=path)
        except Exception:
            path.unlink(missing_ok=True)         # never leave a half-written file behind
            raise
        if status != "COMPLETE":
            path.unlink(missing_ok=True)
            raise SystemExit(f"Download failed: {message} ({url})")
    stamp("Done.")


# -------------------------------------------------------------------- driver
def run(program=None, probe_range=None, at=None, radius=0.15, scan="1", bands=None,
        detectors=None, gap_min=30.0, folder="roman_data", manifest=None, ref="F158",
        list_only=False, max_files=150, yes=False, product_type="l2", since=None, until=None):
    """Notebook-friendly entry point; main() just parses the command line into this."""
    missions = get_missions()
    if probe_range:
        return probe(missions, *probe_range)
    if program is None:
        if since:
            return recent(missions, since, until, [b.upper() for b in bands] if bands else None)
        raise SystemExit("Give --program N, or --since DATE to list new programs, "
                         "or --probe LO HI.")
    crit = {}
    if since:
        end = until or time.strftime("%Y-%m-%d", time.gmtime())
        crit["exposure_start_time"] = f"{since} 00:00:00..{end} 23:59:59"
    stamp(f"Querying program {program} {crit or ''} ...")
    raw = query_all(missions, program=program, product_type=product_type, **crit)
    if raw.empty:
        raise SystemExit(f"MAST lists no {product_type} files for program {program}.")
    df = annotate(raw, gap_min)
    if df.empty:
        raise SystemExit("File names did not match the expected Roman pattern; first names: "
                         f"{raw.fileSetName.head(3).tolist()}")
    summarise(df)
    if at is None and manifest is None and not list_only:
        print("\nNothing downloaded: add --at RA DEC (and --radius) to choose an area.")
        return df
    bands = [b.upper() for b in bands] if bands else None
    sel = choose(df, at, radius, scan, bands, detectors)
    if sel.empty:
        raise SystemExit("No files match that area / scan / filter.")
    print(f"\nSelected {len(sel)} files (scan {scan}, "
          f"{'within %.2f deg of %s' % (radius, at) if at else 'whole field'}):")
    print(sel.groupby(["band", "scan"]).agg(files=("fileSetName", "size"),
                                            pointings=("pointing", "nunique"),
                                            detectors=("det", "nunique")).to_string())
    print(f"About {len(sel) * MB_PER_FILE / 1000:.1f} GB in total.")
    if manifest:
        write_manifest(sel, program, Path(manifest), ref.upper())
    if list_only:
        print("(--list: nothing downloaded)")
        return sel
    if len(sel) > max_files and not yes:
        raise SystemExit(f"{len(sel)} files is more than --max-files {max_files}. Use a smaller "
                         "--radius, fewer --bands, or add --yes if you really want them all.")
    download(missions, sel.fileSetName.drop_duplicates().tolist(), Path(folder))
    return sel


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", type=int, nargs=2, metavar=("LO", "HI"),
                    help="list which program numbers LO..HI have L2 data")
    ap.add_argument("--program", type=int)
    ap.add_argument("--since", help="start date YYYY-MM-DD (exposure start, UTC)")
    ap.add_argument("--until", help="end date YYYY-MM-DD (default: today)")
    ap.add_argument("--at", type=float, nargs=2, metavar=("RA", "DEC"))
    ap.add_argument("--radius", type=float, default=0.15, help="degrees around --at (default 0.15)")
    ap.add_argument("--scan", default="1", help="scan number within each filter, or 'all'")
    ap.add_argument("--bands", nargs="+", help="filters, e.g. F087 F129 F158 (default: all)")
    ap.add_argument("--detectors", type=int, nargs="+")
    ap.add_argument("--gap-min", type=float, default=30.0,
                    help="minutes between exposures that starts a new scan (default 30)")
    ap.add_argument("--folder", default="roman_data")
    ap.add_argument("--manifest")
    ap.add_argument("--ref", default="F158", help="reference filter written to the manifest")
    ap.add_argument("--list", action="store_true", help="show the selection, download nothing")
    ap.add_argument("--max-files", type=int, default=150)
    ap.add_argument("--yes", action="store_true")
    # parse_known_args: harmless under %run in Jupyter, never exits on stray kernel arguments
    a, _ = ap.parse_known_args(argv if argv is not None else sys.argv[1:])
    return run(program=a.program, probe_range=a.probe, at=a.at, radius=a.radius, scan=a.scan,
               bands=a.bands, detectors=a.detectors, gap_min=a.gap_min, folder=a.folder,
               manifest=a.manifest, ref=a.ref, list_only=a.list, max_files=a.max_files, yes=a.yes,
               since=a.since, until=a.until)


if __name__ == "__main__":
    main()
