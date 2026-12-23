"""Lifestyle, preventive-care, care and labour-market variables from the raw UKHLS files.

These are candidate observables for the paper: the things prevention would act on
(smoking, drinking, diet, activity, weight, sleep, loneliness), the prevention
people already receive (health checks and screening), the care they receive
(the 65+ social care module), the care they give, and work and disability
benefits. None of them enters the health measure.

``recode_wave`` turns one wave of ``indresp`` (wave prefix already stripped)
into one row per person with every derived variable that the wave asks; a
variable the wave does not ask is absent, not missing. Negative UKHLS codes are
missing throughout. Which waves ask what, and the codes, are in
``data_cleaning/README.md`` and the docstrings below; the codes were read from
the UK Data Service data dictionaries shipped with the deposit
(``mrdoc/ukda_data_dictionaries.zip``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Every raw item the recode can use; a wave reads the ones it has.
RAW_ITEMS: list[str] = (
    ["smnow", "smever", "smoker", "ncigs", "ecigs1", "smagbg", "aglquit"]
    + [f"auditc{i}" for i in range(1, 6)]
    + ["wkfruit", "wkvege", "fruitamt", "vegeamt", "fruvege"]
    + ["sportsfreq", "sports3freq", "daywlk", "walkpace", "walkfreq", "wkphys"]
    + ["bmi_dv", "hrs_slph", "hrs_slpm", "sclonely"]
    + [f"hlck{i}" for i in range(1, 9)] + ["hlck96", "hlck97"]
    + [f"hlsv{i}" for i in range(1, 12)] + ["hlsv96", "hlsv97"]
    + [f"adl{c}" for c in "abcdefghijklmn"]
    + [f"helpcode{i}" for i in range(1, 12)]
    + [f"helphours{i}" for i in range(1, 12)]
    + [f"helphoursb{i}" for i in range(1, 12)]
    + [f"hlpforma{i}" for i in range(1, 8)] + [f"hlpformb{i}" for i in range(1, 8)]
    + [f"hlpinfa{i}" for i in range(1, 11)] + [f"hlpinfb{i}" for i in range(1, 11)]
    + ["lacare", "paypriv", "careass"]
    + ["aidhh", "aidxhh", "aidhrs", "aidhu1", "aidhu2"]
    + [f"paaid{i}" for i in range(1, 9)]
    + ["jbstat", "paygu_dv", "fimnlabgrs_dv"]
    + ["btype3"] + [f"bendis{i}" for i in range(1, 16)]
)

HEALTH_CHECKS = {1: "chk_dental", 2: "chk_eye", 3: "chk_xray", 4: "chk_bp", 5: "chk_chol",
                 6: "chk_blood", 7: "chk_smear", 8: "chk_breast"}
SERVICES = {1: "svc_district_nurse", 2: "svc_home_help", 3: "svc_meals_on_wheels",
            4: "svc_social_worker", 5: "svc_chiropodist", 6: "svc_alt_medicine",
            7: "svc_psychotherapist", 8: "svc_speech_ot", 9: "svc_physio",
            10: "svc_consultant", 11: "svc_family_planning"}
BENEFITS = {1: "ben_ib", 2: "ben_esa", 3: "ben_sda", 4: "ben_carers", 5: "ben_dla",
            7: "ben_aa", 8: "ben_iidb", 12: "ben_pip", 14: "ben_adp", 15: "ben_padp"}
# Benefits paid because of the respondent's own sickness or disability (not Carer's Allowance).
OWN_DISABILITY = [1, 2, 3, 5, 7, 8, 12, 14, 15]

# Band midpoints, hours a week.
HELP_HOURS = {1: 0.0, 2: 0.5, 3: 2.5, 4: 7.0, 5: 14.5, 6: 27.0, 7: 42.0, 8: 75.0, 9: 120.0}
HELP_HOURS_APPROX = {1: 10.0, 2: 27.0, 3: 42.0}
CARING_HOURS = {1: 2.0, 2: 7.0, 3: 14.5, 4: 27.0, 5: 42.0, 6: 75.0, 7: 120.0, 8: 10.0, 9: 30.0}
# helpcode: 1-10 family, friends and neighbours; 11-17 paid or organised help; 18 "other help".
INFORMAL_CODES = set(range(1, 11))
FORMAL_CODES = set(range(11, 18))
DAYS_A_WEEK = {1: 0.0, 2: 2.0, 3: 5.0, 4: 7.0}          # wkfruit, wkvege
WALK_TIMES_A_WEEK = {1: 7.0, 9: 5.5, 10: 3.5, 3: 1.5, 4: 0.6, 5: 0.35, 6: 0.1, 7: 0.03, 8: 0.0}


def num(d: pd.DataFrame, col: str) -> pd.Series:
    """The column as floats with negative codes missing; all-missing if absent."""
    if col not in d:
        return pd.Series(np.nan, index=d.index)
    s = pd.to_numeric(d[col], errors="coerce")
    return s.where(s >= 0)


def yes_no(s: pd.Series, yes: float = 1, no: float = 2) -> pd.Series:
    return s.map({yes: 1.0, no: 0.0})


def asked(d: pd.DataFrame, cols: list[str]) -> bool:
    return any(c in d for c in cols)


def recode_wave(d: pd.DataFrame) -> pd.DataFrame:
    """One wave of indresp (prefix stripped, ``pidp`` kept) to the derived variables."""
    out = pd.DataFrame({"pidp": d["pidp"].values}, index=d.index)

    # Smoking. b, e: smnow / smever; f-n: smoker. Current smokers give cigarettes a day.
    if asked(d, ["smnow", "smoker"]):
        ever = yes_no(num(d, "smever"))
        # b, e: smnow is asked only of people who have ever smoked.
        now = yes_no(num(d, "smnow")).mask(ever == 0, 0.0).combine_first(yes_no(num(d, "smoker")))
        out["smoke_now"] = now
        out["smoke_ever_reported"] = np.where(now == 1, 1.0, ever) if "smever" in d else now.where(now == 1)
        out["cigs_per_day"] = num(d, "ncigs").where(now == 1)
    if "smagbg" in d:
        out["smoke_age_started"] = num(d, "smagbg").where(lambda s: s.between(5, 90))
    if "aglquit" in d:
        out["smoke_age_quit"] = num(d, "aglquit").where(lambda s: s.between(5, 100))
    if "ecigs1" in d:
        e = num(d, "ecigs1")
        out["ecig_regular"] = e.map({1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 1.0, 6: 1.0})

    # Alcohol: AUDIT-C (g, i, k, m; partly l). No drink in 12 months scores 0.
    if "auditc1" in d:
        any12 = yes_no(num(d, "auditc1"))
        q1 = num(d, "auditc3") - 1
        q2 = num(d, "auditc4") - 1
        q3 = num(d, "auditc5") - 1
        none = (any12 == 0) | (q1 == 0)
        score = (q1 + q2.fillna(0) + q3.fillna(0)).where(q1.notna())
        score = score.mask(none, 0.0)
        out["drink_12m"] = any12
        out["auditc"] = score
        out["auditc_risky"] = (score >= 5).astype(float).where(score.notna())

    # Diet. Days a week (b, e, g, i, k, m); portions a day on the days eaten (g, i, k, m).
    if "wkfruit" in d:
        fd = num(d, "wkfruit").map(DAYS_A_WEEK)
        vd = num(d, "wkvege").map(DAYS_A_WEEK)
        out["fruit_days"] = fd
        out["veg_days"] = vd
        if "fruitamt" in d:
            fa = num(d, "fruitamt").where(fd > 0, 0.0).where(fd.notna())
            va = num(d, "vegeamt").where(vd > 0, 0.0).where(vd.notna())
            per_day = fd / 7 * fa + vd / 7 * va
            out["fruitveg_portions"] = per_day
            out["five_a_day"] = (per_day >= 5).astype(float).where(per_day.notna())
    if "fruvege" in d:
        out["fruitveg_servings_be"] = num(d, "fruvege").where(lambda s: s <= 30)

    # Physical activity: two instruments, not harmonised. b, e: sport and walking; n, o: walking.
    if "sportsfreq" in d:
        f = num(d, "sportsfreq")
        out["sport_moderate_weekly"] = f.isin([1, 2]).astype(float).where(f.notna())
        m = num(d, "sports3freq")
        out["sport_mild_weekly"] = m.isin([1, 2]).astype(float).where(m.notna())
    if "daywlk" in d:
        out["walk_days"] = num(d, "daywlk").where(lambda s: s <= 7)
        out["walk_brisk"] = num(d, "walkpace").map({1: 0.0, 2: 0.0, 3: 1.0, 4: 1.0, 5: 0.0})
    if "walkfreq" in d:
        out["walk_times_week"] = num(d, "walkfreq").map(WALK_TIMES_A_WEEK)
    if "wkphys" in d:
        out["job_physical"] = num(d, "wkphys").map({1: 1.0, 2: 1.0, 3: 0.0, 4: 0.0})

    # Weight (a only), sleep (d, g, j, m), loneliness (i-o).
    if "bmi_dv" in d:
        out["bmi"] = num(d, "bmi_dv").where(lambda s: s.between(12, 70))
    if "hrs_slph" in d:
        h = num(d, "hrs_slph") + num(d, "hrs_slpm").fillna(0) / 60
        out["sleep_hours"] = h.where(h.between(1, 20))
    if "sclonely" in d:
        l = num(d, "sclonely")
        out["lonely"] = l
        out["lonely_often"] = (l == 3).astype(float).where(l.notna())

    # Health checks and screening in the past 12 months (j, l), and services used (j, l).
    if "hlck1" in d:
        answered = pd.concat([num(d, f"hlck{i}") for i in [*HEALTH_CHECKS, 96, 97]], axis=1).notna().any(axis=1)
        for i, name in HEALTH_CHECKS.items():
            out[name] = num(d, f"hlck{i}").where(answered)
    if "hlsv1" in d:
        answered = pd.concat([num(d, f"hlsv{i}") for i in [*SERVICES, 96, 97]], axis=1).notna().any(axis=1)
        for i, name in SERVICES.items():
            out[name] = num(d, f"hlsv{i}").where(answered)

    # Social care module (g, i, k, m), routed to people aged 65 and over.
    if "adla" in d:
        adl = pd.concat([num(d, f"adl{c}") for c in "abcdefghijklmn"], axis=1)
        answered = adl.notna().any(axis=1)
        need = adl.isin([2, 3]).sum(axis=1).astype(float)
        out["adl_need_help_n"] = need.where(answered)
        out["adl_any_need_help"] = (need > 0).astype(float).where(answered)
        formal = pd.Series(0.0, index=d.index)
        informal = pd.Series(0.0, index=d.index)
        other = pd.Series(0.0, index=d.index)
        for k in range(1, 12):
            code = num(d, f"helpcode{k}")
            hrs = num(d, f"helphours{k}").map(HELP_HOURS).combine_first(
                num(d, f"helphoursb{k}").map(HELP_HOURS_APPROX)).fillna(0.0)
            formal += hrs.where(code.isin(FORMAL_CODES), 0.0)
            informal += hrs.where(code.isin(INFORMAL_CODES), 0.0)
            other += hrs.where(code == 18, 0.0)
        out["care_hours_formal"] = formal.where(answered)
        out["care_hours_informal"] = informal.where(answered)
        out["care_hours_other"] = other.where(answered)
        fa = pd.concat([num(d, f"hlpform{x}{i}") for x in "ab" for i in range(1, 8)], axis=1)
        ia = pd.concat([num(d, f"hlpinf{x}{i}") for x in "ab" for i in range(1, 11)], axis=1)
        out["care_formal_any"] = (fa == 1).any(axis=1).astype(float).where(answered)
        out["care_informal_any"] = (ia == 1).any(axis=1).astype(float).where(answered)
        if "lacare" in d:
            out["care_la_funded"] = yes_no(num(d, "lacare"))
            out["care_pays_private"] = yes_no(num(d, "paypriv"))
            out["care_needs_assessed"] = yes_no(num(d, "careass"))

    # Care given (every wave).
    if "aidhh" in d:
        hh = yes_no(num(d, "aidhh"))
        xhh = yes_no(num(d, "aidxhh"))
        out["carer_in_hh"] = hh
        out["carer_outside_hh"] = xhh
        anyc = pd.concat([hh, xhh], axis=1).max(axis=1)
        out["carer_any"] = anyc
        out["carer_hours"] = num(d, "aidhrs").map(CARING_HOURS).where(anyc == 1, 0.0).where(anyc.notna())
        par = (num(d, "aidhu1") == 1) | (num(d, "aidhu2") == 1)
        out["cares_for_parent"] = par.astype(float).where(xhh.notna())
    if "paaid4" in d:
        # Help given to parents outside the household (family networks module).
        pa = pd.concat([num(d, f"paaid{i}") for i in range(1, 9)], axis=1)
        answered = pa.notna().any(axis=1)
        out["helps_parent_personal_care"] = num(d, "paaid4").where(answered)
        out["helps_parent_any"] = (pa.iloc[:, :7] == 1).any(axis=1).astype(float).where(answered)

    # Work and earnings (every wave).
    if "jbstat" in d:
        j = num(d, "jbstat")
        out["jbstat"] = j
        out["employed"] = j.isin([1, 2, 5, 12, 13, 14, 15]).astype(float).where(j.notna())
        out["lt_sick"] = (j == 8).astype(float).where(j.notna())
        out["retired"] = (j == 4).astype(float).where(j.notna())
        out["pay_gross_month"] = num(d, "paygu_dv")
        out["labour_income_month"] = num(d, "fimnlabgrs_dv")

    # Disability benefits (every wave). In a-e the list is asked only of people who name
    # sickness or disability benefits at the benefit-type screener (btype3).
    if "bendis1" in d:
        screened_out = num(d, "btype3") == 0
        cols = {}
        for i, name in BENEFITS.items():
            if f"bendis{i}" in d:
                s = num(d, f"bendis{i}")
                cols[i] = s.mask(screened_out & s.isna(), 0.0)
                out[name] = cols[i]
        own = pd.concat([cols[i] for i in OWN_DISABILITY if i in cols], axis=1)
        out["ben_disability_any"] = (own == 1).any(axis=1).astype(float).where(own.notna().any(axis=1))
    return out


def person_level(pw: pd.DataFrame) -> pd.DataFrame:
    """Per-person summaries of the person-wave file: ever smoked, baseline BMI, first answers."""
    pw = pw.sort_values(["pidp", "wave"])
    g = pw.groupby("pidp")
    person = pd.DataFrame(index=pd.Index(pw["pidp"].unique(), name="pidp"))
    ever = pd.concat([pw["smoke_ever_reported"], pw["smoke_now"].where(pw["smoke_now"] == 1)], axis=1).max(axis=1)
    person["smoke_ever_any"] = ever.groupby(pw["pidp"]).max()
    person["smoke_now_share"] = g["smoke_now"].mean()
    person["n_smoke_waves"] = g["smoke_now"].count()
    person["bmi_w1"] = g["bmi"].first()
    for c in ["auditc", "fruitveg_portions", "sleep_hours", "lonely"]:
        person[f"{c}_mean"] = g[c].mean()
    return person.reset_index()


def smoke_ever_so_far(pw: pd.DataFrame) -> pd.Series:
    """Ever smoked by this wave: any current or ever report at this or an earlier wave."""
    pw = pw.sort_values(["pidp", "wave"])
    rep = pd.concat([pw["smoke_ever_reported"], pw["smoke_now"].where(pw["smoke_now"] == 1)], axis=1).max(axis=1)
    sofar = rep.fillna(-1).groupby(pw["pidp"]).cummax().replace(-1, np.nan)
    return sofar.reindex(pw.index)
