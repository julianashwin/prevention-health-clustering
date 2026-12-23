"""Parents of PSID panel members: links, longevity and health. Proxies for inherited health.

PSID has no genetic data in the public release, but it follows the children of sample
families, so many panel members' parents are in the study themselves. The childbirth and
adoption history (CAH85_23, record type 1 = a birth) names each person's biological mother
and father by PSID ID. This writes one row per person in the panel:

  mother_pid, father_pid           biological parents (1968 interview number x 1000 + person number)
  mother_birth_year, father_...    from the birth record (CAH7)
  birth_weight_oz                  the person's own birth weight, from the mother's birth record
                                   (CAH16; asked from 1985, so mostly people born since the 1950s)
  mother_dead, father_dead         death year known (IND2023ER ER32050); 0 if the parent is in
                                   the individual file with no death recorded
  mother_death_age_lo / _hi        age at death: death year range minus birth year
  mother_last_seen_year            the last wave the parent was in a responding family (sequence
                                   number 1-20); a lower bound on the year of death or censoring
  mother_lifespan_lo               age at death if dead (lower bound of the range), else the age at
                                   the last wave seen alive: a censored lifespan
  mother_in_panel                  the parent has the PSID health measure (was an RP or SP)
  mother_theta_mean, _theta_age_mean, _theta_n   the parent's mean theta, the mean age at those
                                   readings and how many readings
  mother_srh_mean, mother_cond_max, mother_adl_any   the parent's mean self-rated health
                                   (1 excellent ... 5 poor), most conditions ever reported
                                   (cond_count_phys) and any ADL difficulty, over their panel rows
  ... and the same for the father.

Writes data/processed/psid/measures/psid_family.parquet and prints coverage.
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("panel", HERE / "01_build_psid_panel.py")
panel_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel_mod)
decode_death_year = panel_mod.decode_death_year


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/raw/psid/parquet")
    ap.add_argument("--crosswalk", default="data_cleaning/psid/psid_crosswalk.csv")
    ap.add_argument("--panel", default="data/processed/psid/psid_panel.parquet")
    ap.add_argument("--health", default="data/processed/psid/measures/psid_health_measure.parquet")
    ap.add_argument("--out", default="data/processed/psid/measures")
    a = ap.parse_args()
    parq = pathlib.Path(a.parquet)

    panel = pd.read_parquet(a.panel, columns=["pid", "wave", "age", "srh", "cond_count_phys",
                                              "adl_bath_diff", "adl_dress_diff", "adl_eat_diff",
                                              "adl_bed_diff", "adl_walk_diff", "adl_outside_diff",
                                              "adl_toilet_diff"])
    people = pd.DataFrame({"pid": panel.pid.unique()})

    c = pd.read_parquet(parq / "CAH85_23.parquet", columns=["CAH2", "CAH3", "CAH4", "CAH5", "CAH7",
                                                            "CAH10", "CAH11", "CAH16"])
    c = c[c.CAH2 == 1]
    c = pd.DataFrame({"parent": c.CAH3.astype("int64") * 1000 + c.CAH4.astype("int64"),
                      "sex": c.CAH5, "parent_by": c.CAH7.astype(float),
                      "child": c.CAH10.astype("int64") * 1000 + c.CAH11.astype("int64"),
                      "bw": c.CAH16.astype(float)})
    c["parent_by"] = c.parent_by.where(c.parent_by.between(1850, 2010))
    for who, sex in [("mother", 2), ("father", 1)]:
        s = c[c.sex == sex].drop_duplicates("child").set_index("child")
        people[f"{who}_pid"] = people.pid.map(s.parent)
        people[f"{who}_birth_year"] = people.pid.map(s.parent_by)
    bw = c[(c.sex == 2) & c.bw.between(16, 250)].drop_duplicates("child").set_index("child").bw
    people["birth_weight_oz"] = people.pid.map(bw)

    xw = pd.read_csv(a.crosswalk)
    seqv = xw[xw.concept == "ind_seq"].set_index("year").variable
    ind = pd.read_parquet(parq / "IND2023ER.parquet", columns=["ER30001", "ER30002", "ER32050", *seqv.values])
    ipid = ind.ER30001.astype("int64") * 1000 + ind.ER30002.astype("int64")
    lo, hi = decode_death_year(ind.ER32050)
    seen = pd.Series(np.nan, index=ind.index)
    for y, v in seqv.sort_index().items():
        seen = seen.mask(ind[v].between(1, 20), float(y))
    info = pd.DataFrame({"death_lo": lo.values, "death_hi": hi.values, "last_seen": seen.values,
                         "dead_flag": ((ind.ER32050 > 0).astype(float)).values}, index=ipid.values)

    h = pd.read_parquet(a.health, columns=["pid", "age", "theta"])
    hs = h.groupby("pid").agg(theta_mean=("theta", "mean"), theta_age_mean=("age", "mean"),
                              theta_n=("theta", "size"))
    adl = panel.filter(like="adl_").max(axis=1)
    ps = pd.DataFrame({"srh_mean": panel.srh.groupby(panel.pid).mean(),
                       "cond_max": panel.cond_count_phys.groupby(panel.pid).max(),
                       "adl_any": adl.groupby(panel.pid).max()})

    for who in ["mother", "father"]:
        p = people[f"{who}_pid"]
        by = people[f"{who}_birth_year"]
        known = p.isin(info.index)
        people[f"{who}_dead"] = p.map(info.dead_flag).where(known)
        people[f"{who}_death_age_lo"] = p.map(info.death_lo) - by
        people[f"{who}_death_age_hi"] = p.map(info.death_hi) - by
        people[f"{who}_last_seen_year"] = p.map(info.last_seen)
        alive_age = people[f"{who}_last_seen_year"] - by
        people[f"{who}_lifespan_lo"] = people[f"{who}_death_age_lo"].combine_first(alive_age)
        people[f"{who}_in_panel"] = p.isin(hs.index).astype(float).where(p.notna())
        for col in hs.columns:
            people[f"{who}_{col}"] = p.map(hs[col])
        for col in ps.columns:
            people[f"{who}_{col}"] = p.map(ps[col])

    out = pathlib.Path(a.out) / "psid_family.parquet"
    people.to_parquet(out, index=False)
    print(f"wrote {out} ({len(people):,} people)")

    adults = set(panel.loc[panel.age.between(20, 89), "pid"])
    pa = people[people.pid.isin(adults)]
    pd.set_option("display.width", 200)
    print(f"\nshare known among the {len(pa):,} panel people seen at 20-89, and the mean:")
    print(pd.DataFrame({"known": pa.notna().mean(), "mean": pa.mean(numeric_only=True)})
          .drop(["pid", "mother_pid", "father_pid"]).round(3).to_string())
    for who in ["mother", "father"]:
        n = pa[f"{who}_pid"].notna().sum()
        dead = pa[f"{who}_dead"].eq(1).sum()
        age = pa.loc[pa[f"{who}_dead"].eq(1), f"{who}_death_age_lo"]
        print(f"{who}: linked {n:,}; in panel with health {pa[f'{who}_in_panel'].eq(1).sum():,}; "
              f"dead {dead:,} (age at death median {age.median():.0f}, IQR {age.quantile(.25):.0f}-{age.quantile(.75):.0f})")
    both = pa.mother_pid.notna() & pa.father_pid.notna()
    print(f"both parents linked: {both.sum():,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
