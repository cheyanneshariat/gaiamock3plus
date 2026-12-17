"""Compare DR4 orbits with and without one catalog neighbor."""

import argparse
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from gaiamock.dr4 import (
    download_epoch_astrometry,
    perspective_inputs,
    query_gaia_source,
    reduce_epoch_astrometry,
)
from gaiamock3plus import ALData, resolved_pull
from gaiamock3plus.dr4 import fit_dr4
from neighbor_orbit import show_fit


def read_table(path):
    if path.suffix.lower() in (".xml", ".vot", ".votable") or path.name.endswith(
        ".xml.gz"
    ):
        return Table.read(path, format="votable")
    return Table.read(path)


def select_source(table, sid):
    if "source_id" not in table.colnames or table["source_id"].dtype.kind not in "iuUS":
        raise ValueError("Supply exact integer or decimal string source_id values.")
    rows = table[table["source_id"].astype(str) == str(sid)]
    if not len(rows):
        raise ValueError(f"No rows for Gaia DR4 {sid}.")
    return rows


def catalog_row(table, sid):
    if table is None:
        return query_gaia_source(sid)
    rows = select_source(table, sid)
    if len(rows) != 1:
        raise ValueError(f"Expected one catalog row for {sid}.")
    row = rows[0]
    star = {"source_id": sid}
    for key in (
        "ra",
        "dec",
        "parallax",
        "pmra",
        "pmdec",
        "phot_g_mean_mag",
        "bp_rp",
        "nu_eff_used_in_astrometry",
        "tentative_parallax_bias",
        "rv_used_in_astrometry",
        "radial_velocity",
        "radial_velocity_error",
    ):
        if key in rows.colnames and not np.ma.is_masked(row[key]):
            star[key] = float(row[key])
    return star


def compare(table, target, neighbor):
    """Use one set of target positions and J2017.5 catalog geometry."""
    if target["source_id"] == neighbor["source_id"]:
        raise ValueError("Choose two distinct Gaia DR4 IDs.")
    if "ccd_proc_flags" not in table.colnames:
        raise ValueError(
            "Supply standard EPOCH_ASTROMETRY. Photometry alone gives no positions."
        )
    table = select_source(table, target["source_id"])
    if (
        "transit_id" not in table.colnames
        or table["transit_id"].dtype.kind not in "iuUS"
    ):
        raise ValueError("Supply exact integer or decimal string transit IDs.")
    for star in (target, neighbor):
        for key in ("ra", "dec", "pmra", "pmdec", "parallax", "phot_g_mean_mag"):
            if not np.isfinite(star.get(key, np.nan)):
                raise ValueError(
                    f"Missing {key} for {star['source_id']}. Supply your own shifts instead."
                )
    a, b = [
        SkyCoord(star["ra"], star["dec"], unit="deg") for star in (target, neighbor)
    ]
    east, north = a.spherical_offsets_to(b)
    g = target["phot_g_mean_mag"]
    ep = reduce_epoch_astrometry(table, gate4=g < 6)
    print("Transit selection", dict(ep["reasons"]))
    if len(ep["transit_id"]) < 20:
        raise ValueError("Fewer than 20 usable astrometric transits.")
    data = ALData(
        ep["t_ast_yr"], ep["psi"], ep["plx_factor"], ep["ast_obs"], ep["ast_err"]
    )
    shifts = resolved_pull(
        data,
        ep["transit_id"],
        dra_mas=east.mas,
        ddec_mas=north.mas,
        dpmra=neighbor["pmra"] - target["pmra"],
        dpmdec=neighbor["pmdec"] - target["pmdec"],
        delta_parallax_mas=neighbor["parallax"] - target["parallax"],
        g_mag=g,
        neighbor_g_mag=neighbor["phot_g_mean_mag"],
        nu_eff=target.get("nu_eff_used_in_astrometry"),
    )
    fit = fit_dr4(
        ep["t_ast_yr"],
        ep["psi"],
        ep["plx_factor"],
        ep["ast_obs"],
        ep["ast_err"],
        ep["transit_id"],
        source_id=target["source_id"],
        g_mag=g,
        bp_rp=target.get("bp_rp"),
        parallax_bias_mas=target.get("tentative_parallax_bias"),
        perspective=perspective_inputs(target),
        gate4=g < 6,
        pull_mas=shifts,
    )
    ep["shift_mas"] = [shifts[i] for i in ep["transit_id"]]
    return ep, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=int)
    parser.add_argument("neighbor", type=int)
    parser.add_argument(
        "--epochs", type=Path, help="Local standard DR4 EPOCH_ASTROMETRY table"
    )
    parser.add_argument(
        "--catalog", type=Path, help="Local DR4 gaia_source rows for both stars"
    )
    parser.add_argument("--output", type=Path, default=Path("neighbor.png"))
    args = parser.parse_args()
    if args.target == args.neighbor or min(args.target, args.neighbor) <= 0:
        parser.error("Supply two distinct positive source IDs.")
    catalog = read_table(args.catalog) if args.catalog else None
    target = catalog_row(catalog, args.target)
    neighbor = catalog_row(catalog, args.neighbor)
    table = (
        read_table(args.epochs)
        if args.epochs
        else download_epoch_astrometry(args.target)
    )
    ep, fit = compare(table, target, neighbor)
    show_fit(ep, fit, f"Gaia DR4 {args.target}", args.output)


if __name__ == "__main__":
    main()
