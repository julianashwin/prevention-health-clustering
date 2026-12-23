"""Lifestyle, preventive-care, care and labour-market variables from the raw UKHLS files.

Writes, under data/processed/measures/:
  lifestyle.parquet         one row per adult respondent and wave (pidp, wave, age, ...),
                            every variable of measures/lifestyle.py that the wave asks
  lifestyle_person.parquet  per person: ever smoked, wave-1 BMI, means of the
                            repeated items, and the one-shot wave-3 Big Five and
                            cognition scores

Candidate observables only: nothing here enters the health measure or the contracts.
Coverage by wave is printed at the end, among respondents aged 20-89.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from prevention_health_clustering.config import PROCESSED_DATA_DIR, UKHLS_PANEL_DIR
from prevention_health_clustering.data.io import UKHLS_WAVE_DATES, _read_tab_subset
from prevention_health_clustering.measures.lifestyle import (RAW_ITEMS, person_level,
                                                             recode_wave, smoke_ever_so_far)

BIG5 = {"big5a_dv": "big5_agreeable", "big5c_dv": "big5_conscientious", "big5e_dv": "big5_extravert",
        "big5n_dv": "big5_neurotic", "big5o_dv": "big5_open"}
COGNITION = {"cgwri_dv": "cog_immediate_recall", "cgwrd_dv": "cog_delayed_recall",
             "cgvfc_dv": "cog_verbal_fluency", "cgs7ca_dv": "cog_serial7", "cgna_dv": "cog_numeric"}


def main() -> int:
    rows = []
    for letter, info in UKHLS_WAVE_DATES.items():
        w = info["wave_number"]
        cols = ["pidp", f"{letter}_dvage"] + [f"{letter}_{v}" for v in RAW_ITEMS]
        d = _read_tab_subset(UKHLS_PANEL_DIR / f"{letter}_indresp.tab", cols)
        d.columns = [c[len(letter) + 1:] if c.startswith(f"{letter}_") else c for c in d.columns]
        r = recode_wave(d)
        r.insert(1, "wave", w)
        r.insert(2, "age", pd.to_numeric(d["dvage"], errors="coerce").where(lambda s: s >= 0).values)
        rows.append(r)
        print(f"wave {w:2d} ({letter}): {len(r):,} respondents, {r.shape[1] - 3} variables", flush=True)
    pw = pd.concat(rows, ignore_index=True).sort_values(["pidp", "wave"]).reset_index(drop=True)
    pw["smoke_ever_sofar"] = smoke_ever_so_far(pw)

    person = person_level(pw)
    c = _read_tab_subset(UKHLS_PANEL_DIR / "c_indresp.tab", ["pidp"] + [f"c_{v}" for v in [*BIG5, *COGNITION]])
    c.columns = [x[2:] if x.startswith("c_") else x for x in c.columns]
    for v in [*BIG5, *COGNITION]:
        c[v] = pd.to_numeric(c[v], errors="coerce").where(lambda s: s >= 0)
    c = c.rename(columns={**BIG5, **COGNITION})
    c["cog_episodic"] = c["cog_immediate_recall"] + c["cog_delayed_recall"]
    person = person.merge(c, on="pidp", how="left")

    out = PROCESSED_DATA_DIR / "measures"
    pw.to_parquet(out / "lifestyle.parquet", index=False)
    person.to_parquet(out / "lifestyle_person.parquet", index=False)
    print(f"\nwrote lifestyle.parquet ({len(pw):,} person-waves, {pw.shape[1]} columns) and "
          f"lifestyle_person.parquet ({len(person):,} people)")

    adults = pw[pw["age"].between(20, 89)]
    share = adults.drop(columns=["pidp", "wave", "age"]).notna().groupby(adults["wave"]).mean()
    share = share.T.where(lambda t: t > 0)
    pd.set_option("display.width", 250)
    print("\nshare answered among respondents aged 20-89, by wave (blank: not asked):")
    print((share * 100).round(0).to_string(na_rep=""))
    means = adults.drop(columns=["pidp", "wave", "age", "jbstat"]).mean()
    print("\nmean over answered person-waves aged 20-89:")
    print(means.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
