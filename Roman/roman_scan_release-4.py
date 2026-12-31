#!/usr/bin/env python3
"""roman_scan_release.py -- first steps with Roman WFI data on MAST: what is new, which programs are worth using,
and a local copy of their file lists.

Steps (each one a single command; run them in a notebook with %run, or in a terminal with python):

1. WHAT IS NEW?  List every program with imaging exposures in a date window, and mark the ones worth using:
     %run roman_scan_release.py --since 2026-12-24 --until 2026-12-28 --table roman_programs.csv
   Long windows are asked in pieces (--chunk-days 5), so you see progress and a failed piece is retried.
   For each program you get files, pointings per filter, first/last time, sky position, title, and
   "use" or "skip: reason" (engineering programs, spectroscopy, calibration, fewer than 3 filters, very few
   pointings).  The reasons are a rule of thumb: add --include 1091 to keep a program anyway.
   Add --imaging-only to hide the programs marked skip.  --table keeps a running CSV of everything you have
   scanned (with a "new" column for programs you had not seen before), so each later scan is short.

2. SAVE THE FILE LISTS of the programs you want, once, so later steps run offline:
     %run roman_scan_release.py --program 1089 1084 --save-footprints
   Writes roman_<program>_footprints.csv (file name, filter, detector, RA/Dec, exposure time, sky polygon).
   Grism, prism and dark exposures are left out.  Run it again with --refresh when the program has new data.

3. LOOK AT ONE PROGRAM: columns, filters and every scan with times and sky extent:
     %run roman_scan_release.py --program 1089

4. PICK FILES near a position and write a manifest (no download), then download:
     %run roman_scan_release.py --program 1089 --at 314.3 44.0 --radius 0.15 --scan 1 --manifest scan1.json --list
     %run roman_scan_release.py --program 1089 --at 314.3 44.0 --radius 0.15 --scan 1 --manifest scan1.json

Older alternative for finding programs by number:  %run roman_scan_release.py --probe 1050 1200

How scans are found: per filter, exposures are put in time order and a new scan starts when the gap to the previous
exposure is longer than --gap-min (default 30).  Use --scan 1 for the first scan, --scan all for everything.
Each file is about 200 MB.  Always choose a small area (--at/--radius) and look at the --list output first.
The script refuses more than --max-files (default 150) unless you add --yes.

What comes after these steps (not in this file): match the saved file lists to a target catalogue, download only the
files each target needs, mask bad pixels and combine the filters into a colour picture, and keep one summary row per
target.  See the description of the steps that goes with this file.
"""
import argparse
import json
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

MB_PER_FILE = 200.0
IMAGING_BANDS = ["F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"]
KEEP_COLUMNS = ["fileSetName", "optical_element", "detector", "ra", "dec", "exposure_time",
                "exposure_start_time", "s_region", "program"]          # what the footprint files keep
# words in a program title that usually mean calibration, engineering or spectroscopy rather than imaging science
SKIP_WORDS = ("grism", "prism", "dark", "thermal", "alignment", "straylight", "stray light", "maintenance",
              "kinematic", "cooldown", "monitor", "trending", "tracker")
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


def date_windows(since, until, days):
    """Split since..until (YYYY-MM-DD, inclusive) into pieces of at most `days` days."""
    d0 = date.fromisoformat(since)
    d1 = date.fromisoformat(until)
    out = []
    while d0 <= d1:
        e = min(d0 + timedelta(days=max(1, int(days)) - 1), d1)
        out.append((d0.isoformat(), e.isoformat()))
        d0 = e + timedelta(days=1)
    return out


def query_piece(missions, band, start, end, product_type, tries=3):
    """One band, one date piece, with retries (MAST sometimes drops a long query)."""
    window = f"{start} 00:00:00..{end} 23:59:59"
    for k in range(1, tries + 1):
        try:
            return query_all(missions, exposure_start_time=window, optical_element=band,
                             product_type=product_type)
        except Exception as e:
            print(f"  {band} {start}..{end}: attempt {k} of {tries} failed ({type(e).__name__}: {e})")
            time.sleep(3 * k)
    print(f"  {band} {start}..{end}: given up; this piece is missing from the list")
    return pd.DataFrame()


def judge(category, title, n_bands, n_pointings, min_bands=3, min_pointings=10):
    """('use', '') or ('skip', reason): a rule of thumb for imaging science programs."""
    t = str(title).lower()
    if str(category).strip().upper() == "ENG":
        return "skip", "engineering program"
    for w in SKIP_WORDS:
        if w in t:
            return "skip", f"title mentions '{w}'"
    if n_bands < min_bands:
        return "skip", f"only {n_bands} filter(s)"
    if n_pointings < min_pointings:
        return "skip", f"only {n_pointings} pointings"
    return "use", ""


def update_table(path, rows, window):
    """Merge this scan into the running CSV (one row per program and date window); mark programs seen for the first time."""
    path = Path(path)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    seen = set(old["program"].astype(int)) if len(old) else set()
    new = pd.DataFrame(rows)
    new["window"] = window
    new["new"] = [p not in seen for p in new["program"]]
    if len(old):
        old = old[old["window"] != window]
        new = pd.concat([old.drop(columns=["new"], errors="ignore").assign(new=False), new], ignore_index=True)
    new.sort_values(["program", "window"]).to_csv(path, index=False)
    stamp(f"program table: {path} ({len(new)} rows; {int(new['new'].sum())} new this scan)")


def recent(missions, since, until, bands=None, product_type="l2", chunk_days=5, table=None,
           imaging_only=False, include=(), min_bands=3, min_pointings=10):
    """Programs with imaging exposures between two dates (darks are skipped), each marked use / skip."""
    until = until or time.strftime("%Y-%m-%d", time.gmtime())
    pieces = date_windows(since, until, chunk_days)
    frames = []
    for band in (bands or IMAGING_BANDS):
        got = 0
        for start, end in pieces:
            stamp(f"{band}: exposures {start} .. {end} ...")
            df = query_piece(missions, band, start, end, product_type)
            got += len(df)
            if len(df):
                frames.append(df)
        stamp(f"{band}: {got} files in {len(pieces)} piece(s)")
    if not frames:
        print("No imaging files found in that window (try a wider --since/--until).")
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).drop_duplicates("fileSetName").reset_index(drop=True)
    ann = annotate(df)
    if ann.empty:
        print("MAST returned files, but none had the usual Roman file-name pattern, e.g. "
              f"{df.fileSetName.head(3).tolist()}")
        return ann
    title = next((c for c in df.columns if "title" in c.lower()), None)
    cat = next((c for c in df.columns if c.lower() in ("program_category", "category")), None)
    rows = []
    for prog, g in ann.groupby("program"):
        a = ann.loc[g.index]
        per_band = g.groupby("band").pointing.nunique()
        t = str(df.loc[g.index, title].iloc[0]) if title and g.index[0] in df.index else ""
        c = str(df.loc[g.index, cat].iloc[0]) if cat and g.index[0] in df.index else ""
        verdict, why = judge(c, t, len(per_band), g.pointing.nunique(), min_bands, min_pointings)
        if int(prog) in include:
            verdict, why = "use", "you asked for it (--include)"
        rows.append(dict(program=int(prog), files=len(g), pointings=g.pointing.nunique(), n_bands=len(per_band),
                         bands_pointings=" ".join(f"{b}:{n}" for b, n in per_band.items()),
                         first=a.when.min().strftime("%Y-%m-%d %H:%M") if a.when.notna().any() else "",
                         last=a.when.max().strftime("%Y-%m-%d %H:%M") if a.when.notna().any() else "",
                         ra=round(float(g.ra.median()), 3), dec=round(float(g.dec.median()), 3),
                         category=c, title=t, keep=verdict, reason=why))
    print(f"\n{'program':>8} {'files':>6} {'point.':>6}  {'use?':4}  {'pointings per filter':52} {'first':16} {'last':16} "
          f"{'RA':>8} {'Dec':>8}  title")
    for r in rows:
        if imaging_only and r["keep"] != "use":
            continue
        print(f"{r['program']:>8} {r['files']:>6} {r['pointings']:>6}  {r['keep']:4}  {r['bands_pointings']:52} "
              f"{r['first']:16} {r['last']:16} {r['ra']:8.3f} {r['dec']:8.3f}  {r['category']} {r['title']}"
              + (f"   [{r['reason']}]" if r["keep"] != "use" else ""))
    use = [r["program"] for r in rows if r["keep"] == "use"]
    print(f"\n{len(use)} of {len(rows)} programs look useful for imaging: {use}")
    if table:
        update_table(table, rows, f"{since}..{until}")
    if use:
        print(f"Next: %run roman_scan_release.py --program {' '.join(str(p) for p in use)} --save-footprints")
    ann.attrs["programs"] = rows
    return ann


def save_footprints(missions, programs, refresh=False):
    """roman_<program>_footprints.csv for each program: every imaging L2 file, with position, filter and sky polygon."""
    out = []
    for p in programs:
        path = Path(f"roman_{p}_footprints.csv")
        if path.exists() and not refresh:
            stamp(f"{path} is already here ({len(pd.read_csv(path))} files); add --refresh to ask MAST again")
            out.append(path)
            continue
        stamp(f"program {p}: asking MAST for all L2 files ...")
        raw = query_all(missions, program=p, product_type="l2")
        if raw.empty:
            print(f"  program {p}: MAST lists no L2 files")
            continue
        df = raw[[c for c in KEEP_COLUMNS if c in raw.columns]].copy()
        n_all = len(df)
        df = df[df["optical_element"].astype(str).str.match(r"^F\d{3}$")]      # imaging only: no GRISM / PRISM / DARK
        df.to_csv(path, index=False)
        stamp(f"program {p}: {len(df)} imaging files saved to {path}"
              + (f" ({n_all - len(df)} grism/prism/dark files left out)" if n_all > len(df) else ""))
        out.append(path)
    return out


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
    if df.empty:
        return df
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
        list_only=False, max_files=150, yes=False, product_type="l2", since=None, until=None,
        chunk_days=5, table=None, imaging_only=False, include=(), min_bands=3, min_pointings=10,
        save_fp=False, refresh=False, programs=None):
    """Notebook-friendly entry point; main() just parses the command line into this."""
    missions = get_missions()
    if probe_range:
        return probe(missions, *probe_range)
    if save_fp:
        progs = list(programs or ([program] if program else []))
        if not progs:
            raise SystemExit("--save-footprints needs --program N (one or more program numbers).")
        return save_footprints(missions, progs, refresh)
    if program is None:
        if since:
            return recent(missions, since, until, [b.upper() for b in bands] if bands else None,
                          chunk_days=chunk_days, table=table, imaging_only=imaging_only,
                          include=set(include or ()), min_bands=min_bands, min_pointings=min_pointings)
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
    ap.add_argument("--program", type=int, nargs="+", help="program number(s); several only with --save-footprints")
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
    ap.add_argument("--chunk-days", type=int, default=5, help="ask MAST for this many days at a time (default 5)")
    ap.add_argument("--table", help="running CSV of the programs you have scanned, e.g. roman_programs.csv")
    ap.add_argument("--imaging-only", action="store_true", help="hide the programs marked skip")
    ap.add_argument("--include", type=int, nargs="+", default=[], help="program numbers to mark use whatever the rules say")
    ap.add_argument("--min-bands", type=int, default=3, help="a program needs this many filters to be marked use")
    ap.add_argument("--min-pointings", type=int, default=10, help="and this many pointings")
    ap.add_argument("--save-footprints", action="store_true", help="write roman_<program>_footprints.csv for --program")
    ap.add_argument("--refresh", action="store_true", help="with --save-footprints: ask MAST again even if the file exists")
    # parse_known_args: harmless under %run in Jupyter, never exits on stray kernel arguments
    a, _ = ap.parse_known_args(argv if argv is not None else sys.argv[1:])
    progs = a.program
    return run(program=(progs[0] if progs else None), probe_range=a.probe, at=a.at, radius=a.radius, scan=a.scan,
               bands=a.bands, detectors=a.detectors, gap_min=a.gap_min, folder=a.folder,
               manifest=a.manifest, ref=a.ref, list_only=a.list, max_files=a.max_files, yes=a.yes,
               since=a.since, until=a.until, chunk_days=a.chunk_days, table=a.table, imaging_only=a.imaging_only,
               include=a.include, min_bands=a.min_bands, min_pointings=a.min_pointings,
               save_fp=a.save_footprints, refresh=a.refresh, programs=progs)


if __name__ == "__main__":
    main()
