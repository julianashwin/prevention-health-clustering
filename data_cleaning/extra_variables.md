# Lifestyle and family-history variables (UKHLS and PSID)

Candidate observables built in December 2026 for the types-against-observables, targeting and
cost exercises. None of them enters a health measure or a contract. All outputs are under
`data/` (gitignored); run the builders after the existing pipeline.

```bash
cd ~/Documents/GitHub/prevention-health-clustering
PYTHONPATH=src .venv/bin/python data_cleaning/09_build_lifestyle.py
PYTHONPATH=src .venv/bin/python data_cleaning/10_build_family.py
.venv/bin/python data_cleaning/psid/06_build_psid_lifestyle.py
.venv/bin/python data_cleaning/psid/07_build_psid_family.py
```

Each takes under a minute and prints its coverage tables. Join on `pidp, wave` (UKHLS) or
`pid, wave` (PSID); the person files join on the id alone. The column definitions are in each
builder's docstring and, for the UKHLS lifestyle recodes, in
`src/prevention_health_clustering/measures/lifestyle.py`.

## Outputs

| File | Unit | Contents |
|---|---|---|
| `measures/lifestyle.parquet` | UKHLS person-wave, 601,795 rows | smoking, AUDIT-C, diet, activity, BMI, sleep, loneliness, health checks and screening, services used, the 65+ social care module, caring, work, disability benefits |
| `measures/lifestyle_person.parquet` | UKHLS person | ever smoked, wave-1 BMI, means of repeated items, wave-3 Big Five and cognition |
| `measures/family.parquet` | UKHLS person-wave | mother and father alive, their ages, co-residence |
| `measures/family_person.parquet` | UKHLS person | parents' pidp, parental death before 14, parental education and occupation, bounds on the age at losing each parent, linked parents' own theta and death, help given to parents |
| `psid/measures/psid_lifestyle.parquet` | PSID RP/SP-wave, 170,710 rows | vigorous, light and strength activity, drinking, smoking history, vaping (2021+), life satisfaction (2009+), wealth 1999-2023 |
| `psid/measures/psid_childhood.parquet` | PSID person, 22,462 | health before 17, missed school, parents smoked, 17 childhood conditions (asked once, 2007+) |
| `psid/measures/psid_family.parquet` | PSID person, 25,628 | biological parents from the birth history, their birth and death years, age at death, censored lifespan, their own theta, self-rated health, conditions and ADLs; own birth weight |

## Coverage on the samples we use

UKHLS, share of the 38,963 contract people with at least one and at least three answers:

| Item | Waves | Any | 3+ |
|---|---|---|---|
| Smoking now | b, e, f-n | 100% | 84% |
| AUDIT-C | g, i, k, (l), m | 80% | 57% |
| Fruit and veg days / portions | b, e, g, i, k, m / g, i, k, m | 100% / 81% | 72% / 54% |
| Moderate sport weekly | b, e | 59% | n/a |
| Walking frequency | n, o | 52% | n/a |
| BMI | a | 73% | n/a |
| Sleep hours | d, g, j, m | 94% | 50% |
| Loneliness | i-o | 72% | 61% |
| Health checks (BP, cholesterol, screening) | j, l | 66% | n/a |
| ADL help needed and care hours (65+) | g, i, k, m | 22% | 12% |
| Caring, employment, disability benefits | all | 100% | 100% |
| Big Five, cognition | c | 69%, 74% | n/a |

UKHLS family history: mother alive is known for 94-99% of respondents in the waves that ask
(a, c, e, g, i, k, m) and about half in n and o; parental death before 14 for 95% of
contract people; 4,997 contract people have a mother, and 3,248 a father, who is a sample
member with the health measure (367 and 369 of those parents died in the panel).

PSID, among the 25,489 panel people seen at 20-89: activity and drinking 94-100% of
person-waves in every wave; childhood items 88% of people; mother linked 10,142 (8,509 with
the health measure, 3,047 dead, median age at death 75), father 7,593 (5,727; 2,647; 74),
both 7,244; birth weight 10% (people born since the 1950s).

## Checks

Signs are as expected on the contract and PSID samples: current smokers, the often lonely,
disability-benefit recipients and the non-employed have lower theta at every age; within an
age band people whose mother is alive have higher theta. The parent-child correlation of
mean theta is 0.32 (mother) and 0.27 (father) in UKHLS and 0.33 and 0.24 in PSID. Risky
drinkers and people eating five a day have higher theta; people who had a BP check have
lower theta (care goes to the sick), so both need care in interpretation. PSID theta falls
monotonically in childhood health (0.15 for excellent to -0.50 for poor).

## Caveats

- **The UKHLS living-relatives question excludes relatives in the household.**
  `mother_alive` adds back co-resident parents (their pidp in the household that wave) and
  any parent given an age. Without that, young adults living at home look motherless.
- **Smoking.** f-n ask only "do you smoke"; "ever smoked" is asked only in b and e (and in
  PSID). `smoke_ever_sofar` is therefore missing for never-smokers who joined after wave e.
- **Activity in UKHLS** uses two instruments (sport and walking in b and e; walking
  frequency in n and o) that are not harmonised and are not a panel.
- **Disability benefits, waves a-e**: the list is asked only of people naming sickness or
  disability benefits at a screener; everyone screened out is coded 0.
- **Care hours** are band midpoints (hours a week, last week). Formal = paid or organised
  helpers (codes 11-17); "other help" (18) is kept separately. Not priced yet.
- **PSID physical activity changes wording in 2005** (from "vigorous activity or sports
  such as heavy housework" to "vigorous activity for at least 10 minutes causing heavy
  sweating"); light activity weekly falls from 85% to 76% at the break.
- **PSID drinking**: 1999-2003 ask drinks a day in four bands, 2005+ frequency and
  quantity. `heavy_drinker` (3+ a day on average) is the harmonised flag (2-3% in every
  wave). 2023 asks "do you drink" instead of "do you ever drink", and the share drinking
  falls from 60% to 50%.
- **PSID parents' lifespan** (`*_lifespan_lo`) is censored for living parents. Use it with
  the parent's birth year or in a survival model; its raw correlation with the child's
  health picks up the child's age.
- **Genetic data.** Neither release in `data/raw` has genotypes or polygenic indices. Both
  studies distribute them separately under restricted access.
