"""PSID lifestyle variables the panel builder does not carry, for the RP and the SP, 1999-2023.

The panel (01_build_psid_panel.py) already has BMI, current and ever smoking, wealth from
2009, K6, family out-of-pocket medical spending, insurance and hospital stays. This adds,
from the family files:

  activity      vig_per_week, light_per_week (1999+), strength_per_week (2005+): times a
                week in leisure time (number of times x the time unit; never = 0).
                1999-2003 ask "vigorous physical activity or sports, such as heavy
                housework, aerobics, running..." and "light physical activity, such as
                walking, dancing, gardening..."; 2005+ ask "vigorous activities for at
                least 10 minutes that cause heavy sweating" and "light or moderate". The
                wording change is a break at 2005; vig_weekly / light_weekly flag at least
                once a week.
  alcohol       drinks (ever drinks, H20); 1999-2003 drinks_day_cat (1 less than one a
                day ... 4 five or more); 2005+ drink_freq (1 less than monthly ... 6 every
                day), drinks_per_occasion, binge_days (days with 4/5+ drinks in the last
                year) and drinks_per_week = occasions a week x drinks per occasion. Non-
                drinkers are 0. heavy_drinker: 3+ drinks a day on average (1999-2003
                categories 3-4; 2005+ drinks_per_week >= 21).
  smoking       cigs_now (H14), cigs_past (H17), smoke_age_first (H15), smoke_age_reg_start
                (H19), smoke_age_quit (H18)
  childhood     2007+, asked once per person (later waves code "already collected"):
                child_health (1 excellent ... 5 poor), child_missed_school, parents_smoked
                and 17 conditions before age 17. Carried to every row of the person in
                psid_childhood.parquet (one row per person).
  life_sat      2009+, 1 completely ... 5 not at all satisfied; asked of the family
                respondent, so put on that person's row only.
  wealth_imp    family wealth including home equity (WEALTH2), 1999-2007 from the WLTH
                supplements and 2009+ from the panel, so the series runs 1999-2023.

Variables are located by question number within each person's block, anchored on the
crosswalk's verified H13 "smoke cigarettes" variable for that wave and person: the SP's
questions in 1999-2005 are numbered 24 above the RP's (H37 for H13), and from 2007 both
use the same numbers with -HD/-WF or -RP/-SP suffixes. Every match is printed, and the
build stops if a concept matches twice in one block.

Writes data/processed/psid/measures/psid_lifestyle.parquet (pid, wave, ...) and
psid_childhood.parquet (pid, ...).
"""

from __future__ import annotations

import argparse
import pathlib
import re

import numpy as np
import pandas as pd

WAVES = list(range(1999, 2024, 2))
UNIT_PER_WEEK = {2: 7.0, 3: 1.0, 4: 0.5, 5: 12 / 52, 6: 1 / 52}
DRINK_OCC_PER_WEEK = {1: 0.1, 2: 0.23, 3: 0.7, 4: 1.0, 5: 3.5, 6: 7.0}
CHILDHOOD = {25: "child_health", 26: "child_missed_school", 27: "child_measles", 28: "child_mumps",
             29: "child_chickenpox", 30: "child_sight", 31: "parents_smoked", 32: "child_asthma",
             33: "child_diabetes", 34: "child_respiratory", 35: "child_speech", 36: "child_allergy",
             37: "child_heart", 38: "child_ear", 39: "child_epilepsy", 40: "child_headaches",
             41: "child_stomach", 42: "child_high_bp", 43: "child_depression", 44: "child_drug_alcohol",
             45: "child_other_psych"}
QPAT = re.compile(r"^H(\d+)([A-Z]?)(?=[^A-Z]|[A-Z]{2})")


def concept_for(year: int, q: int, sub: str, label: str) -> str | None:
    """Name of the concept a block question measures, or None."""
    L = label.upper()
    if q in (11, 12) and not re.search(r"ACTIVITY|ACTVTY", L):
        return None
    if year <= 2003:
        if q == 11:
            return "light_unit" if " PER" in L else "light_freq"
        if q == 12:
            return "vig_unit" if " PER" in L else "vig_freq"
    else:
        if q == 12 and sub in "ABC":
            kind = {"A": "vig", "B": "light", "C": "strength"}[sub]
            return f"{kind}_unit" if "TIME UNIT" in L else f"{kind}_freq"
    if q == 14:
        return "cigs_now"
    if q == 15:
        return "smoke_age_first"
    if q == 17:
        return "cigs_past"
    if q == 18:
        return "smoke_age_quit"
    if q == 19:
        # 2021+: H19A-C are vaping questions; H19 itself is the age of regular smoking.
        return {"": "smoke_age_reg_start", "A": "vaped", "C": "vape_days30"}.get(sub)
    if q == 20:
        # 2023 asks "drink" (not "ever drink") and adds H20A "ever drank" for non-drinkers.
        return "drinks" if sub == "" else None
    if q == 21:
        if year <= 2003:
            return "drinks_day_cat"
        return {"A": "drink_freq", "B": "drinks_per_occasion", "C": "binge_days"}.get(sub)
    if year >= 2007 and q in CHILDHOOD and ("B4" in L or "MISSED" in L):
        return CHILDHOOD[q]
    return None


def locate(labels: pd.DataFrame, year: int, person: str, anchor: str) -> dict[str, str]:
    num = pd.to_numeric(labels["variable"].str[2:], errors="coerce")
    a = int(anchor[2:])
    win = labels[(num >= a - 15) & (num <= a + 50)]
    found: dict[str, str] = {}
    for var, lab in zip(win["variable"], win["label"]):
        m = QPAT.match(lab)
        if not m:
            continue
        q, sub = int(m.group(1)), m.group(2)
        if person == "SP" and year <= 2005:
            q -= 24
        c = concept_for(year, q, sub, lab)
        if c is None:
            continue
        if c in found:
            raise SystemExit(f"{year} {person}: {c} matches both {found[c]} and {var} ({lab})")
        found[c] = var
    return found


def per_week(freq: pd.Series, unit: pd.Series) -> pd.Series:
    f = freq.where(freq <= 200)
    w = f * unit.map(UNIT_PER_WEEK)
    return w.mask(f == 0, 0.0).clip(upper=28)


def age_item(s: pd.Series) -> pd.Series:
    return s.where(s.between(1, 97))


def yn(s: pd.Series) -> pd.Series:
    return s.map({1: 1.0, 5: 0.0})


def recode(df: pd.DataFrame, year: int) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for k in ["vig", "light", "strength"]:
        if f"{k}_freq" in df:
            out[f"{k}_per_week"] = per_week(df[f"{k}_freq"], df[f"{k}_unit"])
            out[f"{k}_weekly"] = (out[f"{k}_per_week"] >= 1).astype(float).where(out[f"{k}_per_week"].notna())
    drinks = yn(df["drinks"])
    out["drinks"] = drinks
    if "drinks_day_cat" in df:
        c = df["drinks_day_cat"].where(df["drinks_day_cat"].between(1, 4)).mask(drinks == 0, 0.0)
        out["drinks_day_cat"] = c
        out["heavy_drinker"] = (c >= 3).astype(float).where(c.notna())
    if "drink_freq" in df:
        f = df["drink_freq"].where(df["drink_freq"].between(1, 6))
        n = df["drinks_per_occasion"].where(df["drinks_per_occasion"].between(1, 25))
        out["drink_freq"] = f.mask(drinks == 0, 0.0)
        out["drinks_per_occasion"] = n.mask(drinks == 0, 0.0)
        out["binge_days"] = df["binge_days"].where(df["binge_days"].between(0, 365)).mask(drinks == 0, 0.0)
        occ = f.map(DRINK_OCC_PER_WEEK)
        if year >= 2023:
            # Code 1 becomes "did not drink in the last year" in 2023.
            occ = occ.mask(f == 1, 0.0)
        wk = (occ * n.fillna(0).where(occ > 0, 0.0)).where(occ.notna()).mask(drinks == 0, 0.0)
        out["drinks_per_week"] = wk
        out["heavy_drinker"] = (wk >= 21).astype(float).where(wk.notna())
    for c in ["cigs_now", "cigs_past"]:
        if c in df:
            out[c] = df[c].where(df[c].between(1, 200))
    for c in ["smoke_age_first", "smoke_age_quit", "smoke_age_reg_start"]:
        if c in df:
            out[c] = age_item(df[c])
    if "vaped" in df:
        v = yn(df["vaped"])
        out["vapes"] = v
        out["vape_days30"] = df["vape_days30"].where(df["vape_days30"].between(1, 30)).mask(v == 0, 0.0)
    for c in CHILDHOOD.values():
        if c in df:
            out[c] = df[c].where(df[c].between(1, 5)) if c == "child_health" else yn(df[c])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/raw/psid/parquet")
    ap.add_argument("--crosswalk", default="data_cleaning/psid/psid_crosswalk.csv")
    ap.add_argument("--panel", default="data/processed/psid/psid_panel.parquet")
    ap.add_argument("--out", default="data/processed/psid/measures")
    a = ap.parse_args()
    parq = pathlib.Path(a.parquet)
    xw = pd.read_csv(a.crosswalk)
    anchors = xw[xw.concept == "smoke_now"].set_index(["year", "person"]).variable
    famid = xw[xw.concept == "fam_id"].set_index("year").variable
    panel = pd.read_parquet(a.panel, columns=["pid", "wave", "role", "fam_id", "self_report", "wealth"])

    rows = []
    for y in WAVES:
        labels = pd.read_csv(parq / f"FAM{y}ER_labels.csv", usecols=["variable", "label"])
        lab = labels.set_index("variable").label
        maps = {p: locate(labels, y, p, anchors[(y, p)]) for p in ["RP", "SP"]}
        ls = labels[labels.label.str.contains("LIFE SATISFACTION", case=False)].variable.tolist()
        cols = {famid[y], *ls} | {v for m in maps.values() for v in m.values()}
        fam = pd.read_parquet(parq / f"FAM{y}ER.parquet", columns=sorted(cols))
        for p, m in maps.items():
            if sorted(maps["RP"]) != sorted(m):
                raise SystemExit(f"{y}: RP and SP blocks differ: {sorted(set(maps['RP']) ^ set(m))}")
            d = fam[[*m.values()]].rename(columns={v: k for k, v in m.items()}).astype(float)
            r = recode(d, y)
            r.insert(0, "fam_id", fam[famid[y]].astype(float).values)
            r.insert(1, "role", p)
            r.insert(2, "wave", y)
            if ls:
                s = fam[ls[0]].astype(float)
                r["life_sat_fam"] = s.where(s.between(1, 5)).values
            rows.append(r)
        print(f"{y}: " + "; ".join(f"{p}: " + ", ".join(f"{k}={v}" for k, v in sorted(m.items()))
                                    for p, m in maps.items() if p == "RP"), flush=True)
        print(f"      SP: " + ", ".join(f"{k}={v} ({lab[v][:28]})" for k, v in sorted(maps['SP'].items())
                                        if k in ('vig_freq', 'drinks', 'child_health')), flush=True)
    fam_rows = pd.concat(rows, ignore_index=True)
    pw = panel.merge(fam_rows, on=["wave", "fam_id", "role"], how="left")

    # Life satisfaction belongs to the family respondent.
    if "life_sat_fam" in pw:
        pw["life_sat"] = pw["life_sat_fam"].where(pw["self_report"] == 1)
        pw = pw.drop(columns="life_sat_fam")

    # Wealth 1999-2007 from the WLTH supplements, 2009+ already in the panel.
    w = []
    for y in range(1999, 2008, 2):
        lab = pd.read_csv(parq / f"WLTH{y}_labels.csv", usecols=["variable", "label"])
        idv = lab[lab.label.str.contains("FAMILY ID", case=False)].variable.iloc[0]
        wv = lab[lab.label.str.contains(r"IMP WEALTH W/ EQUITY", case=False)].variable.iloc[0]
        d = pd.read_parquet(parq / f"WLTH{y}.parquet", columns=[idv, wv])
        w.append(pd.DataFrame({"wave": y, "fam_id": d[idv].astype(float), "wealth_early": d[wv].astype(float)}))
    pw = pw.merge(pd.concat(w), on=["wave", "fam_id"], how="left")
    pw["wealth_imp"] = pw["wealth"].combine_first(pw["wealth_early"])
    pw = pw.drop(columns=["wealth_early", "wealth", "fam_id", "self_report"])

    child_cols = [c for c in CHILDHOOD.values() if c in pw]
    child = (pw.sort_values(["pid", "wave"]).groupby("pid")[child_cols].first()
             .dropna(how="all").reset_index())
    pw = pw.drop(columns=child_cols)

    out = pathlib.Path(a.out)
    pw.to_parquet(out / "psid_lifestyle.parquet", index=False)
    child.to_parquet(out / "psid_childhood.parquet", index=False)
    print(f"\nwrote psid_lifestyle.parquet ({len(pw):,} rows, {pw.shape[1]} columns) and "
          f"psid_childhood.parquet ({len(child):,} people)")

    pd.set_option("display.width", 250)
    age = pd.read_parquet(a.panel, columns=["pid", "wave", "age"])
    pw = pw.merge(age, on=["pid", "wave"])
    adults = pw[pw.age.between(20, 89)]
    share = adults.drop(columns=["pid", "wave", "role", "age"]).notna().groupby(adults.wave).mean()
    print("\nshare answered among RP and SP aged 20-89, by wave (blank: not asked):")
    print((share.T.where(lambda t: t > 0) * 100).round(0).to_string(na_rep=""))
    print("\nmeans by wave, aged 20-89:")
    keep = ["vig_weekly", "light_weekly", "strength_weekly", "drinks", "heavy_drinker", "drinks_per_week",
            "cigs_now", "smoke_age_reg_start", "life_sat"]
    print(adults.groupby("wave")[keep].mean().round(2).to_string())
    print("\nchildhood items, share yes among people asked:")
    print(child.drop(columns=["pid", "child_health"]).mean().round(3).to_string())
    print("child_health distribution:", child.child_health.value_counts(normalize=True).sort_index().round(3).to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
