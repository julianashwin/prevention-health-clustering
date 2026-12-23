"""Family-history variables from the raw UKHLS files: proxies for the inherited part of health.

UKHLS has no genetic data in this deposit, so these are the proxies it does carry:
whether each parent is alive at each wave and how old they are, early parental death,
the parents' own health where a parent is a sample member, and the care respondents
give their parents. Writes, under data/processed/measures/:

family.parquet          one row per adult respondent and wave:
  mother_alive, father_alive
      1 if the parent is alive: named as a living relative outside the household
      (lvrel1, lvrel2; waves a, c, e, g, i, k, m), co-resident that wave (the parent's
      pidp, mnpid / fnpid, is in the respondent's household), or given an age (maage,
      paage; the age is asked only of a living parent, and also in n and o).
      0 if the living-relatives question was answered without naming the parent and
      the parent is not in the household. Missing otherwise.
      The question excludes relatives in the household, which is why co-residence is
      added back.
  mother_age, father_age    the parent's age as reported, when alive and outside the household
  mother_coresident, father_coresident

family_person.parquet   one row per person:
  mother_pidp, father_pidp  natural parents' pidp where UKHLS records one (indall)
  mother_dead_at14, father_dead_at14   maju / paju == 3 (xwavedat)
  mother_educ, father_educ  maedqf / paedqf, 1 no school ... 5 degree (97 other -> missing)
  mother_soc1, father_soc1  first digit of the SOC 2010 code when the respondent was 14
  mother_lost_age_lo / _hi, father_...   the respondent's age at the last wave the
      parent was reported alive and at the first wave reported not alive: bounds on
      the respondent's age at losing the parent. _lo is the respondent's last age with
      the parent alive; _hi missing if never reported dead.
  mother_alive_last_age, father_...    the parent's oldest reported age while alive
      (a lower bound on the parent's lifespan)
  mother_dead_by_last_report, father_...   the parent's status at the respondent's last
      report (1 dead, 0 alive)
  mother_in_panel, father_in_panel     the parent has the health measure
  mother_theta_mean, mother_theta_age_mean, mother_theta_n   the parent's mean theta,
      the mean age at those readings, and how many there are (same for father)
  mother_died_in_panel, father_...     xwavedat dcsedfl_dv == 1 (death learnt at a later wave)
  mother_last_obs_age, father_...      the parent's age at their last interview
  helps_parent_personal_care_ever, cares_for_parent_ever, helps_parent_any_ever
      from lifestyle.parquet (run 09 first)

Coverage is printed at the end, overall and on the clustering contract.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from prevention_health_clustering.config import PROCESSED_DATA_DIR, UKHLS_PANEL_DIR
from prevention_health_clustering.data.io import UKHLS_WAVE_DATES, _read_tab_subset

CONTRACT = PROCESSED_DATA_DIR / "contracts" / "health_lifecycle_20_89_minobs3_v1" / "long.csv"


def pos(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    return s.where(s >= 0)


def wave_rows() -> pd.DataFrame:
    rows = []
    for letter, info in UKHLS_WAVE_DATES.items():
        w = info["wave_number"]
        p = f"{letter}_"
        ind = _read_tab_subset(UKHLS_PANEL_DIR / f"{letter}_indresp.tab",
                               ["pidp", p + "hidp", p + "dvage", p + "maage", p + "paage"]
                               + [p + f"lvrel{i}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 96)])
        ind.columns = [c[len(p):] if c.startswith(p) else c for c in ind.columns]
        all_ = _read_tab_subset(UKHLS_PANEL_DIR / f"{letter}_indall.tab",
                                ["pidp", p + "hidp", p + "mnpid", p + "fnpid"])
        all_.columns = [c[len(p):] if c.startswith(p) else c for c in all_.columns]
        members = set(zip(all_["hidp"], all_["pidp"]))
        d = ind.merge(all_[["pidp", "mnpid", "fnpid"]], on="pidp", how="left")
        out = pd.DataFrame({"pidp": d["pidp"], "wave": w, "age": pos(d["dvage"])})
        lv = [c for c in d.columns if c.startswith("lvrel")]
        lv_answered = pd.concat([pos(d[c]) for c in lv], axis=1).notna().any(axis=1) if lv else pd.Series(False, index=d.index)
        for who, lvcol, agecol, idcol in [("mother", "lvrel1", "maage", "mnpid"),
                                          ("father", "lvrel2", "paage", "fnpid")]:
            pid = pd.to_numeric(d[idcol], errors="coerce")
            cores = pd.Series([(h, q) in members for h, q in zip(d["hidp"], pid)], index=d.index) & (pid > 0)
            age = pos(d[agecol]) if agecol in d else pd.Series(np.nan, index=d.index)
            age = age.where(age.between(30, 115))
            named = pos(d[lvcol]) if lvcol in d else pd.Series(np.nan, index=d.index)
            alive = pd.Series(np.nan, index=d.index)
            alive[lv_answered] = 0.0
            alive[(named == 1) | cores | age.notna()] = 1.0
            out[f"{who}_alive"] = alive
            out[f"{who}_age"] = age
            out[f"{who}_coresident"] = cores.astype(float)
        out["parent_ids"] = list(zip(pd.to_numeric(d["mnpid"], errors="coerce"),
                                     pd.to_numeric(d["fnpid"], errors="coerce")))
        rows.append(out)
        print(f"wave {w:2d} ({letter}): {len(out):,} respondents; mother alive known "
              f"{out['mother_alive'].notna().mean():.0%}, father {out['father_alive'].notna().mean():.0%}",
              flush=True)
    return pd.concat(rows, ignore_index=True)


def loss_bounds(pw: pd.DataFrame, who: str) -> pd.DataFrame:
    a = pw[["pidp", "age", f"{who}_alive", f"{who}_age"]].dropna(subset=[f"{who}_alive"])
    alive = a[a[f"{who}_alive"] == 1]
    dead = a[a[f"{who}_alive"] == 0]
    lo = alive.groupby("pidp")["age"].max()
    hi = dead.groupby("pidp")["age"].min()
    last = a.sort_values("age").groupby("pidp")[f"{who}_alive"].last()
    out = pd.DataFrame({f"{who}_lost_age_lo": lo, f"{who}_lost_age_hi": hi,
                        f"{who}_alive_last_age": alive.groupby("pidp")[f"{who}_age"].max(),
                        f"{who}_dead_by_last_report": 1 - last})
    # A parent reported dead and then alive again is a reporting error: keep the bounds only
    # when the first "not alive" comes after the last "alive".
    bad = out[f"{who}_lost_age_hi"] < out[f"{who}_lost_age_lo"]
    out.loc[bad, f"{who}_lost_age_hi"] = np.nan
    return out


def main() -> int:
    pw = wave_rows()

    ids = pw[["pidp", "parent_ids"]].copy()
    ids["mother_pidp"] = [m for m, _ in ids["parent_ids"]]
    ids["father_pidp"] = [f for _, f in ids["parent_ids"]]
    pw = pw.drop(columns="parent_ids")
    person = pd.DataFrame(index=pd.Index(pw["pidp"].unique(), name="pidp"))
    for who in ["mother", "father"]:
        s = ids.loc[ids[f"{who}_pidp"] > 0].groupby("pidp")[f"{who}_pidp"].first()
        person[f"{who}_pidp"] = s

    x = _read_tab_subset(UKHLS_PANEL_DIR / "xwavedat.tab",
                         ["pidp", "maju", "paju", "maedqf", "paedqf", "masoc10_cc", "pasoc10_cc",
                          "dcsedfl_dv", "birthy"]).set_index("pidp")
    person["mother_dead_at14"] = (pos(x["maju"]) == 3).astype(float).where(pos(x["maju"]).notna()).reindex(person.index)
    person["father_dead_at14"] = (pos(x["paju"]) == 3).astype(float).where(pos(x["paju"]).notna()).reindex(person.index)
    person["mother_educ"] = pos(x["maedqf"]).where(lambda s: s <= 5).reindex(person.index)
    person["father_educ"] = pos(x["paedqf"]).where(lambda s: s <= 5).reindex(person.index)
    person["mother_soc1"] = (pos(x["masoc10_cc"]) // 100).where(lambda s: s.between(1, 9)).reindex(person.index)
    person["father_soc1"] = (pos(x["pasoc10_cc"]) // 100).where(lambda s: s.between(1, 9)).reindex(person.index)
    for who in ["mother", "father"]:
        person = person.join(loss_bounds(pw, who))

    # Parents who are sample members: their own health and survival.
    h = pd.read_parquet(PROCESSED_DATA_DIR / "measures" / "health_measure.parquet",
                        columns=["pidp", "age", "theta"])
    hs = h.groupby("pidp").agg(theta_mean=("theta", "mean"), theta_age_mean=("age", "mean"),
                               theta_n=("theta", "size"))
    last_age = pw.dropna(subset=["age"]).groupby("pidp")["age"].max()
    died = (pos(x["dcsedfl_dv"]) == 1).astype(float)
    for who in ["mother", "father"]:
        p = person[f"{who}_pidp"]
        person[f"{who}_in_panel"] = p.isin(hs.index).astype(float).where(p.notna())
        for c in hs.columns:
            person[f"{who}_{c}"] = p.map(hs[c])
        person[f"{who}_died_in_panel"] = p.map(died).where(p.notna())
        person[f"{who}_last_obs_age"] = p.map(last_age)

    life = PROCESSED_DATA_DIR / "measures" / "lifestyle.parquet"
    if life.exists():
        lf = pd.read_parquet(life, columns=["pidp", "helps_parent_personal_care", "helps_parent_any",
                                            "cares_for_parent"])
        ever = lf.groupby("pidp").max()
        person = person.join(ever.add_suffix("_ever"))
    else:
        print("lifestyle.parquet not found: run 09_build_lifestyle.py for the caring columns")

    person = person.reset_index()
    out = PROCESSED_DATA_DIR / "measures"
    pw.to_parquet(out / "family.parquet", index=False)
    person.to_parquet(out / "family_person.parquet", index=False)
    print(f"\nwrote family.parquet ({len(pw):,} person-waves) and family_person.parquet ({len(person):,} people)")

    pd.set_option("display.width", 200)
    contract = set(pd.read_csv(CONTRACT, usecols=["pidp"])["pidp"])
    cp = person[person["pidp"].isin(contract)]
    summary = pd.DataFrame({"all people: share known": person.notna().mean(),
                            "contract: share known": cp.notna().mean(),
                            "contract: mean": cp.mean(numeric_only=True)}).drop("pidp")
    print(f"\nperson-level, all {len(person):,} people and the {len(cp):,} contract people:")
    print(summary.round(3).to_string())
    for who in ["mother", "father"]:
        n_link = cp[f"{who}_in_panel"].eq(1).sum()
        n_dead = cp[f"{who}_died_in_panel"].eq(1).sum()
        n_bounds = (cp[f"{who}_lost_age_hi"].notna() & cp[f"{who}_lost_age_lo"].notna()).sum()
        n_before = (cp[f"{who}_lost_age_hi"].notna() & cp[f"{who}_lost_age_lo"].isna()).sum()
        print(f"contract: {who} linked with health measure {n_link:,}, died in panel {n_dead:,}; "
              f"loss of {who} seen between two waves {n_bounds:,}, before the first report {n_before:,}")
    a = pw[pw["age"].between(20, 89)]
    print("\nshare with each parent alive, by respondent's age band (person-waves where known):")
    band = pd.cut(a["age"], [19, 29, 39, 49, 59, 69, 79, 89])
    print(a.groupby(band, observed=True)[["mother_alive", "father_alive"]].mean().round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
