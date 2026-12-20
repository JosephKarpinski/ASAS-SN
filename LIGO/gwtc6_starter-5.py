#!/usr/bin/env python
"""
GWTC-6.0 (O4c) starter: (1) catalog query, (2) strain download + Q-transform.

Install:  pip install gwosc gwpy requests pandas matplotlib h5py corner

Usage:
    python gwtc6_starter.py catalog                  # table of events -> gwtc6_events.csv
    python gwtc6_starter.py qscan [EVENT]            # strain + Q-transform plots (default: loudest clean event)
    python gwtc6_starter.py pe GW250701_203440       # download PE file from Zenodo, corner plots
    python gwtc6_starter.py pe GW250701_203440 "<analysis label>"   # pick a specific analysis

Notes (from the GWTC-6.0 release page):
  * 4096 s of calibrated strain per event, 16384 Hz, with a 4096 Hz decimated version.
  * Detectors are H1, L1, V1. Strain is not calibrated below 10 Hz.
  * 101 candidates have p_astro > 0.5 in at least one search; 67 with FAR < 1/yr got full PE.
  * Catalog name string and JSON field names should be checked against the Event Portal
    (https://gwosc.org/eventapi/html/GWTC/) -- this script has not been run against the live API.
"""
import sys
import requests
import pandas as pd

def _in_notebook() -> bool:
    try:
        get_ipython()          # noqa: F821  (only defined under IPython/Jupyter)
        return True
    except NameError:
        return False


def _backend():
    """Use the non-interactive backend for scripts; keep the inline backend in notebooks."""
    if not _in_notebook():
        import matplotlib
        matplotlib.use("Agg")


def _show(path: str):
    """Display a saved PNG inline when running in a notebook."""
    if _in_notebook():
        from IPython.display import Image, display
        display(Image(filename=path))


CATALOG = "GWTC-6.0"
JSON_URL = f"https://gwosc.org/eventapi/json/{CATALOG}/"


# ----------------------------------------------------------------------------
# 1. Catalog query
# ----------------------------------------------------------------------------
def fetch_catalog() -> pd.DataFrame:
    """Pull the event table from the Event Portal JSON endpoint."""
    r = requests.get(JSON_URL, timeout=60)
    r.raise_for_status()
    events = r.json()["events"]          # dict keyed by "<name>-v<version>"
    rows = []
    for key, ev in events.items():
        rows.append({
            "key": key,
            "name": ev.get("commonName"),
            "version": ev.get("version"),
            "gps": ev.get("GPS"),
            "far_yr": ev.get("far"),
            "p_astro": ev.get("p_astro"),
            "snr": ev.get("network_matched_filter_snr"),
            "m1_src": ev.get("mass_1_source"),
            "m2_src": ev.get("mass_2_source"),
            "mchirp_src": ev.get("chirp_mass_source"),
            "dL_mpc": ev.get("luminosity_distance"),
            "z": ev.get("redshift"),
            "chi_eff": ev.get("chi_eff"),
        })
    df = pd.DataFrame(rows).sort_values("gps").reset_index(drop=True)

    # --- flags for filtering ---------------------------------------------------
    # has_masses : the portal lists source-frame masses (a rough proxy for "got full PE")
    # has_PE     : a PE posterior file exists in the Zenodo record (authoritative)
    # pe_size_gb : size of that file (None if no file)
    # vetoed     : in KNOWN_VETOED (the release page names GW250210_123213; the portal JSON
    #              field for vetoes, if any, is unverified, so this list is maintained by hand)
    # clean      : passes FAR/p_astro cuts, has PE, and is not vetoed
    df["has_masses"] = df["m1_src"].notna()
    try:
        listing = zenodo_listing()
        df["has_PE"] = df["name"].isin(listing)
        df["pe_size_gb"] = df["name"].map(lambda n: listing[n]["size"] / 1e9 if n in listing else None)
    except Exception as e:                              # Zenodo unreachable: fall back to masses
        print(f"  (could not read Zenodo listing: {e}; has_PE falls back to has_masses)")
        df["has_PE"] = df["has_masses"]
        df["pe_size_gb"] = None
    df["vetoed"] = df["name"].isin(KNOWN_VETOED)
    df["clean"] = ((df.far_yr < 1) & (df.p_astro > 0.5) & df.has_PE & ~df.vetoed)
    return df


KNOWN_VETOED = {"GW250210_123213"}   # H1-only glitch; vetoed but included in the release

# Loudest event in the first catalog run: network SNR 48.3, d_L ~200 Mpc, FAR ~1e-5/yr, p_astro 0.99,
# m1~35, m2~31 Msun (portal values, v2). Confirm it is still on top with cmd_catalog().
FIRST_TARGET = "GW250207_115645"


def pick_targets(df: pd.DataFrame, n: int = 10, max_gb: float | None = None) -> pd.DataFrame:
    """Loudest clean events (FAR<1/yr, p_astro>0.5, has PE, not vetoed). Optional PE size cap."""
    t = df[df.clean]
    if max_gb is not None:
        t = t[t.pe_size_gb.isna() | (t.pe_size_gb <= max_gb)]
    return t.sort_values("snr", ascending=False).head(n)[
        ["name", "snr", "far_yr", "p_astro", "m1_src", "m2_src", "dL_mpc", "pe_size_gb"]]


def cmd_catalog():
    df = fetch_catalog()
    print(f"{len(df)} events in {CATALOG}")
    print(df.head(15).to_string())
    # Example cuts
    good = df[(df.far_yr < 1) & (df.p_astro > 0.5)]
    print(f"\n{len(good)} events with FAR < 1/yr and p_astro > 0.5")
    print(good[["name", "m1_src", "m2_src", "dL_mpc", "snr"]].describe())
    print(f"\nflags: has_PE={int(df.has_PE.sum())}  vetoed={int(df.vetoed.sum())}  "
          f"clean={int(df.clean.sum())}")
    odd = df[(df.far_yr < 1) & (df.p_astro > 0.5) & ~df.clean]
    if len(odd):
        print("passes FAR/p_astro cuts but not 'clean':")
        print(odd[["name", "snr", "has_masses", "has_PE", "vetoed"]].to_string())
    print("\nbest first targets (loudest clean events):")
    print(pick_targets(df).to_string())
    df.to_csv("gwtc6_events.csv", index=False)
    print("wrote gwtc6_events.csv")
    return df


# ----------------------------------------------------------------------------
# 2. Strain download + Q-transform
# ----------------------------------------------------------------------------
def _fetch_clean_strain(ifo: str, gps: float, windows=(1024, 256, 64), min_side=16.0):
    """Fetch strain around `gps`, shrinking the window until it is available and NaN-free.

    Why: each event file covers only ~4096 s, and a request that reaches even 1 s past the
    file (e.g. gps +/- 2048 with a fractional GPS) is reported as 'Cannot find a GWOSC
    dataset'. Strain can also contain NaNs (gaps), which make q_transform raise
    'Input signal contains non-numerical values'. We keep the NaN-free stretch that
    contains the event and require at least `min_side` seconds on each side of it.
    """
    import numpy as np
    from gwpy.timeseries import TimeSeries

    last_err = None
    for w in windows:
        try:
            # 4096 Hz is plenty for BNS/BBH inspiral+merger; use sample_rate=16384 for high-f work
            ts = TimeSeries.fetch_open_data(ifo, gps - w, gps + w, sample_rate=4096, cache=True)
        except Exception as e:
            last_err = e
            continue
        bad = ~np.isfinite(ts.value)
        if not bad.any():
            return ts, w
        # keep the finite stretch around the event
        fs = ts.sample_rate.value
        i0 = int(round((gps - ts.t0.value) * fs))
        bad_idx = np.flatnonzero(bad)
        left = bad_idx[bad_idx < i0]
        right = bad_idx[bad_idx >= i0]
        lo = (left.max() + 1) if left.size else 0
        hi = right.min() if right.size else len(ts)
        if bad[i0 - 1:i0 + 2].any():
            print(f"    {ifo}: NaN at the event time (window {w} s); detector data missing here")
            return None, w
        t_lo, t_hi = ts.t0.value + lo / fs, ts.t0.value + hi / fs
        if gps - t_lo >= min_side and t_hi - gps >= min_side:
            print(f"    {ifo}: {100*bad.mean():.1f}% NaN in +/-{w} s; using clean stretch "
                  f"[{t_lo - gps:+.1f}, {t_hi - gps:+.1f}] s about the event")
            return ts.crop(t_lo, t_hi), w
        last_err = ValueError(f"NaN gaps within {min_side:.0f} s of the event (window {w} s)")
    print(f"    {ifo}: no usable strain ({last_err})")
    return None, None


def cmd_qscan(event: str, ifos=("H1", "L1", "V1"), out_half=0.5):
    _backend()
    import matplotlib.pyplot as plt
    from gwosc import datasets

    gps = datasets.event_gps(event)
    print(f"{event}: GPS {gps}")

    # Which strain files does GWOSC list for this event? (diagnostic; API may vary by version)
    try:
        from gwosc.locate import get_event_urls
        for ifo in ifos:
            urls = get_event_urls(event, detector=ifo, sample_rate=4096, format="hdf5")
            print(f"  {ifo}: {len(urls)} event file(s) listed")
    except Exception as e:
        print(f"  (could not list event files: {e})")

    for ifo in ifos:
        ts, used = _fetch_clean_strain(ifo, gps)
        if ts is None:
            continue
        print(f"  {ifo}: using {ts.duration.value:.0f} s of strain")

        # Whiten with a PSD estimated from the segment, then band-pass
        white = ts.whiten(fftlength=4, overlap=2).bandpass(20, 500)
        # Q-transform around the event (whitened internally)
        qt = ts.q_transform(
            frange=(20, 500), qrange=(4, 64),
            outseg=(gps - out_half, gps + out_half),
            whiten=True,
        )

        # Whitened time series around the event
        fig = white.crop(gps - out_half, gps + out_half).plot(figsize=(8, 3))
        fig.gca().set_ylabel("Whitened strain")
        fig.gca().set_title(f"{event}  {ifo}  whitened 20-500 Hz")
        fig.savefig(f"{event}_{ifo}_whitened.png", dpi=150)
        plt.close(fig)
        _show(f"{event}_{ifo}_whitened.png")

        # gwpy's spectrogram plotting handles axes/scales
        plot = qt.plot(figsize=(8, 4))
        ax = plot.gca()
        ax.set_epoch(gps)
        ax.set_yscale("log")
        ax.set_ylim(20, 500)
        ax.set_title(f"{event}  {ifo}  Q-transform")
        ax.colorbar(label="Normalized energy", clim=(0, 25))
        plot.savefig(f"{event}_{ifo}_qscan.png", dpi=150)
        print(f"  {ifo}: wrote {event}_{ifo}_qscan.png")
        _show(f"{event}_{ifo}_qscan.png")


# ----------------------------------------------------------------------------
# 3. Parameter-estimation posteriors from Zenodo + corner plots
# ----------------------------------------------------------------------------
PE_RECORD = "24406113"                     # GWTC-6.0 PE data release (v1), 72 files, ~48 GB
PE_PREFIX = "IGWN-GWTC6p0-31a88669f_20-"   # shared prefix of all files in that record
PE_SUFFIX = "-combined_PEDataRelease.hdf5"
# Per-event files range from ~130 MB to ~6.6 GB. Pick events deliberately.
# Smallest listed on the record page: GW250701_203440 (134.5 MB).

# Parameters for the plots (PESummary names)
MASS_PARAMS = ["mass_1_source", "mass_2_source", "chirp_mass_source", "luminosity_distance"]


_ZENODO_CACHE: dict = {}


def zenodo_listing() -> dict:
    """{event_name: {"file": fname, "url": url, "size": bytes}} for the PE record (cached)."""
    import re
    if not _ZENODO_CACHE:
        meta = requests.get(f"https://zenodo.org/api/records/{PE_RECORD}", timeout=60)
        meta.raise_for_status()
        for f in meta.json()["files"]:
            m = re.search(r"(GW\d{6}_\d{6})" + re.escape(PE_SUFFIX) + "$", f["key"])
            if m:
                _ZENODO_CACHE[m.group(1)] = {"file": f["key"], "url": f["links"]["self"],
                                             "size": f["size"]}
    return _ZENODO_CACHE


def zenodo_file_url(event: str) -> tuple[str, str, int]:
    """Return (filename, url, size_bytes) for an event's PE file."""
    listing = zenodo_listing()
    if event not in listing:
        raise SystemExit(f"{event} has no PE file in record {PE_RECORD}. "
                         f"{len(listing)} events do, e.g.: {sorted(listing)[:5]}")
    e = listing[event]
    return e["file"], e["url"], e["size"]


def download(url: str, dest: str, chunk=1 << 20):
    import os
    if os.path.exists(dest):
        print(f"  using cached {dest}")
        return
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(dest + ".part", "wb") as fh:
            for blk in r.iter_content(chunk):
                fh.write(blk)
                done += len(blk)
                if total:
                    print(f"\r  {done/1e6:8.1f} / {total/1e6:.1f} MB", end="", flush=True)
    os.replace(dest + ".part", dest)
    print()


def load_posteriors(path: str) -> dict:
    """Return {analysis_label: DataFrame} for every analysis that has posterior_samples.

    The internal layout is not documented on the release page, so this walks the file
    rather than assuming group names. Check GWTC6p0_PE_data_release.ipynb on the Zenodo
    record for the canonical access pattern.
    """
    import h5py
    import numpy as np
    out = {}
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if name.endswith("posterior_samples") and isinstance(obj, h5py.Dataset):
                label = name.rsplit("/posterior_samples", 1)[0]
                arr = obj[()]
                if arr.dtype.names:                      # compound dtype (PESummary default)
                    out[label] = pd.DataFrame({n: arr[n] for n in arr.dtype.names})
                else:                                    # plain 2-D array + parameter_names
                    names = [n.decode() if isinstance(n, bytes) else n
                             for n in obj.parent["parameter_names"][()]]
                    out[label] = pd.DataFrame(np.asarray(arr), columns=names)
        f.visititems(visit)
    return out


def cmd_pe(event: str, label: str | None = None, max_gb: float = 2.0):
    """Download an event's PE file and make corner plots.

    max_gb: refuse to download files larger than this (files run 0.13-6.6 GB);
            raise it deliberately, e.g. cmd_pe(event, max_gb=8).
    """
    _backend()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import corner

    fname, url, size = zenodo_file_url(event)
    print(f"{fname}: {size/1e9:.2f} GB")
    import os
    if size / 1e9 > max_gb and not os.path.exists(fname):
        raise SystemExit(f"  larger than max_gb={max_gb}; call cmd_pe('{event}', max_gb={size/1e9+0.5:.1f}) "
                         "to download anyway")
    print("downloading")
    download(url, fname)

    post = load_posteriors(fname)
    print("analyses found:")
    for k, v in post.items():
        print(f"  {k:60s} {len(v):8d} samples")

    # Prefer a mixed-waveform analysis, else first one; override with the `label` argument
    if label is None:
        mixed = [k for k in post if "mixed" in k.lower()]
        label = mixed[0] if mixed else next(iter(post))
    df = post[label]
    print(f"using: {label}")

    params = [p for p in MASS_PARAMS if p in df.columns]
    missing = set(MASS_PARAMS) - set(params)
    if missing:
        print(f"  not in file: {sorted(missing)}; available e.g. {list(df.columns)[:15]}")

    # Summary: median and 90% interval
    for p in params:
        lo, med, hi = df[p].quantile([0.05, 0.5, 0.95])
        print(f"  {p:22s} {med:9.3f}  (+{hi-med:.3f} / -{med-lo:.3f})")

    labels = {"mass_1_source": r"$m_1^{\rm src}$ [M$_\odot$]",
              "mass_2_source": r"$m_2^{\rm src}$ [M$_\odot$]",
              "chirp_mass_source": r"$\mathcal{M}^{\rm src}$ [M$_\odot$]",
              "luminosity_distance": r"$d_L$ [Mpc]"}

    fig = corner.corner(df[params].to_numpy(), labels=[labels[p] for p in params],
                        quantiles=[0.05, 0.5, 0.95], levels=(0.5, 0.9),
                        show_titles=True, title_fmt=".1f", plot_datapoints=False,
                        color="C0")
    fig.suptitle(f"{event}  ({label})", y=1.02)
    fig.savefig(f"{event}_pe_corner.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {event}_pe_corner.png")
    _show(f"{event}_pe_corner.png")

    # Compare waveform-model analyses on one pair, if more than one is present
    if len(post) > 1 and {"mass_1_source", "luminosity_distance"} <= set(df.columns):
        fig, ax = plt.subplots(figsize=(7, 5.5))
        handles = []
        for i, (k, d) in enumerate(post.items()):
            if {"mass_1_source", "luminosity_distance"} <= set(d.columns):
                color = f"C{i}"
                corner.hist2d(d["mass_1_source"].to_numpy(), d["luminosity_distance"].to_numpy(),
                              ax=ax, levels=(0.9,), color=color, plot_datapoints=False,
                              plot_density=False, plot_contours=True, no_fill_contours=True,
                              contour_kwargs={"linewidths": 1.5})
                short = k.split(":", 1)[1] if ":" in k else k     # drop the "C00:" prefix
                handles.append(Line2D([], [], color=color, lw=1.8,
                                      label=f"{short}  (N={len(d)})"))
        ax.legend(handles=handles, fontsize=8, loc="upper right", framealpha=0.9)
        ax.set_xlabel(labels["mass_1_source"])
        ax.set_ylabel(labels["luminosity_distance"])
        ax.set_title(f"{event}: 90% contours, all analyses")
        fig.savefig(f"{event}_pe_models.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {event}_pe_models.png")
        _show(f"{event}_pe_models.png")


if _in_notebook():
    # Notebook: sys.argv belongs to the kernel, so don't parse it. Call the functions directly:
    #     df = cmd_catalog()                    # table with has_PE / vetoed / clean flags
    #     cmd_qscan(FIRST_TARGET)               # loudest clean event
    #     cmd_pe("GW250701_203440")             # small PE file; cmd_pe(FIRST_TARGET, max_gb=...) for the big one
    print("Loaded. Call cmd_catalog(), cmd_qscan(event) or cmd_pe(event[, label, max_gb]).")
    print(f"FIRST_TARGET = {FIRST_TARGET}  (negative control: {sorted(KNOWN_VETOED)})")
elif __name__ == "__main__":
    cmds = ("catalog", "qscan", "pe")
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] == "catalog":
        cmd_catalog()
    elif sys.argv[1] == "qscan":
        cmd_qscan(sys.argv[2] if len(sys.argv) > 2 else FIRST_TARGET)
    else:
        cmd_pe(sys.argv[2] if len(sys.argv) > 2 else "GW250701_203440",
               sys.argv[3] if len(sys.argv) > 3 else None)
