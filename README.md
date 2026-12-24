# Predicting repeat donors for World Vision Australia

[![CI](https://github.com/jaganck/wva-donor-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/jaganck/wva-donor-analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://github.com/astral-sh/ruff)
![Type checked](https://img.shields.io/badge/types-mypy%20strict-2a6db2)
![Coverage](https://img.shields.io/badge/coverage-90%25%2B-brightgreen)

A full analytics pipeline that takes six raw donor data tables, cleans and joins
them, and predicts which first time one off donors will give again. Built for a
Deakin Master of Business Analytics capstone with World Vision Australia as the
client.

The whole thing runs from one command and reproduces every number and figure
below. The real data is private, so the repo also ships a made up sample with
the same layout, which the tests, CI and the walkthrough notebook run on.

```bash
pip install -r requirements.txt && pip install --no-deps -e .
python -m wva_donors --sample     # try it now on the made up sample
```

**Contents:** [The problem](#the-problem) ·
[Results](#headline-numbers) · [What brings donors back](#what-makes-a-donor-come-back) ·
[How it works](#how-it-works) · [Running it](#running-it) ·
[Testing and quality](#testing-and-quality) · [Layout](#repository-layout)

---

## The problem

World Vision Australia gets a large number of one off donors, people who give
once (a Christmas appeal, a disaster response) and are never seen again. Turning
even a slice of them into repeat givers is far cheaper than finding brand new
donors. The charity wanted to know two things:

1. **Who is likely to give again, so outreach can be aimed at them.**
2. **What makes a first time donor come back.**

## The result in one line

A model that, when it ranks donors by how likely they are to return, puts donors
into a top group that comes back at **81%** against a **41%** base rate. If the
fundraising team can only call a fraction of donors, this tells them which
fraction to call.

## Headline numbers

| Metric | Value | What it means |
|---|---|---|
| Donors analysed | 41,855 | fresh one off donors, after removing people who were already regular givers |
| Repeat rate (base) | 40.6% | share who gave a second one off gift within 24 months |
| XGBoost Cohen's Kappa | 0.34 | agreement well above chance on held out donors |
| XGBoost AUC | 0.74 | ranks a random repeat donor above a random non repeat donor 74% of the time |
| Precision | 70% | when the model flags a likely repeat donor, it is right 7 times in 10 |
| Top decile repeat rate | 81% | the 10% the model ranks highest come back at double the base rate |
| Bottom decile repeat rate | 12% | the 10% it ranks lowest rarely come back |

All metrics are measured on a held out test set of 10,464 donors that the model
never saw during training. Every number above is read from
[`outputs/metrics.json`](outputs/metrics.json), and a test checks the README
and that file still agree.

## The lift: why this is useful, not just accurate

Accuracy hides the real value. The point of the model is to **rank** donors so
the team can work the top of the list first. Split the test donors into ten
equal groups by predicted probability:

![Actual repeat rate in each decile of predicted probability](outputs/figures/lift_by_decile.png)

*Each bar is one tenth of the 10,464 held out donors, ranked by the XGBoost
score. Orange bars sit above the 40.6% base rate (deciles 1 to 4), grey bars sit
at or below it (deciles 5 to 10).*

| Group (ranked) | Actual repeat rate | Lift vs base |
|---|---|---|
| Top 10% | 81% | 2.0x |
| Top 20% | 68% | 1.7x |
| Middle | around base | ~1x |
| Bottom 10% | 12% | 0.3x |

The repeat rate falls smoothly from 81% at the top to 12% at the bottom. That
smooth drop is the sign the model is genuinely sorting donors, not guessing.

## What makes a donor come back

The strongest driver is **how they were first acquired**:

- **Direct Mail** donors come back at **80%**, and they come back **fast**: a
  median of about **324 days** to the second gift.
- **Website** donors come back at under **40%**, and the ones who do take a
  median of about **five years**.

![Repeat rate for the six busiest first gift channels](outputs/figures/repeat_by_channel.png)

*Share of donors in each of the six busiest first gift channels who gave again
within 24 months. The dashed line is the overall rate (41%). Direct Mail, Events
and CC Inbound sit well above it, Legacy just above, and Website and Retail
Stand below it.*

So a Direct Mail donor and a Website donor are not the same donor at all. The
survival analysis makes the timing gap clear.

![Share of donors still without a second gift over time, by channel](outputs/figures/survival_by_channel.png)

*Kaplan-Meier curves for the four biggest channels, over the first three years.
A curve that drops faster means donors come back sooner. Direct Mail falls below
half within the first year, while Website and Retail Stand are still above 60%
at three years.*

The size of the first gift matters far less than the channel: every gift band
comes back at roughly the base rate, with the smallest gifts slightly ahead
([chart](outputs/figures/repeat_by_gift_size.png)).

## What the model relies on, and whether to trust its numbers

Feature importances alone can mislead, so the model is explained with SHAP,
which splits each prediction into the contribution of every feature. It confirms
the story above: acquisition channel is by far the strongest driver, with Direct
Mail pushing a donor toward returning and Website pushing against, followed by
product category and first gift size.

![SHAP summary of the most important features](outputs/figures/shap_summary.png)

The model also outputs a probability for each donor, and those probabilities are
checked for calibration: among the donors it scores at 0.7, about 70% really do
give again. Both the raw and calibrated curves sit close to the diagonal, so the
numbers can be read as genuine probabilities, not just a ranking (Brier score
0.20).

![Reliability of the predicted probabilities](outputs/figures/calibration.png)

## Who the donors are: RFM segments

Alongside the predictive model, the whole donor base is segmented by Recency,
Frequency and Monetary value, the standard first step a fundraising team takes
when deciding who to contact. It splits donors into plain language groups:
Champions give recently, often and generously (mean total around $17,000),
while the At risk group are high value donors who have gone quiet, which is
exactly where retention effort pays off.

![Donor base by RFM segment](outputs/figures/rfm_segments.png)

The model says *who will come back*; RFM says *who is already most valuable*.
Together they tell the team where to spend attention.

## How it works

```mermaid
flowchart LR
    raw[(Six raw tables)] --> clean[1. Clean]
    clean --> feat[2. Build features]
    feat --> eda[3. EDA charts]
    feat --> model[4. Logistic + XGBoost + LightGBM]
    model --> shap[5. SHAP explain]
    clean --> rfm[6. RFM segments]
    feat --> surv[7. Kaplan-Meier]
    model --> out[(metrics.json + figures)]
    shap --> out
    rfm --> out
    surv --> out
    eda --> out
```

The pipeline is seven stages, each a module in `src/wva_donors/`:

1. **Clean** (`clean.py`) reads all six raw tables, fixes the encodings, repairs
   rows broken by commas inside free text, drops bouncebacks and placeholder
   dates, and forces IDs to a common type so the tables join cleanly.
2. **Build features** (`features.py`) finds each donor's first and second gift,
   defines the target, removes donors who were already regular givers, and
   builds features that are all known at the first gift.
3. **EDA** (`eda.py`) draws the descriptive charts.
4. **Model** (`model.py`) trains a logistic regression baseline, an XGBoost
   model and a LightGBM model, scores them on a held out test set, calibrates
   the probabilities, and builds the lift table.
5. **Explain** (`explain.py`) uses SHAP to show which features push a donor
   toward giving again and in which direction.
6. **RFM** (`rfm.py`) segments the whole donor base by Recency, Frequency and
   Monetary value into plain language groups (Champions, At risk, Lapsed...).
7. **Survival** (`survival.py`) runs a Kaplan-Meier analysis of time to the
   second gift, handling donors who have not had time to give again yet.

`pipeline.py` runs all seven in order. Every fixed decision (the window, the
seed, the feature lists, the file names) lives in `config.py`. An optional
eighth step, hyperparameter tuning with Optuna (`tune.py`), is kept out of the
default run because a search is slow; run it with `wva-tune` when you want to
re tune.

### The target

A donor counts as a repeat donor if their **second one off gift landed within 24
months of their first**. The 24 month window was chosen after checking the gap
distribution and testing a 12 month window, which gave a weaker signal.

### Avoiding data leakage

The model is only allowed to use what the charity would actually know at the
moment of the first gift. Concretely:

- Donors who already had a **regular giving commitment before their first one off
  gift** are removed (19,161 of them). They were never fresh one off donors, so
  predicting their return would be cheating.
- Every feature (channel, product, state, Helix segment, age, gift size, gift
  month) is taken **at or before the first gift**. Nothing from after the gift
  being predicted from is used. A test guards the feature lists against
  anything from after the first gift sneaking in.

### Why Cohen's Kappa, not accuracy

The base is close to a 40/60 split, so a lazy model that guessed "will not
return" every time would still score decently on raw accuracy while being
useless. Kappa measures agreement above what chance would give, so it does not
reward that. It is the honest headline metric here.

## Running it

Needs Python 3.12 or newer.

```bash
git clone https://github.com/jaganck/wva-donor-analysis.git
cd wva-donor-analysis
python -m venv .venv && source .venv/bin/activate
make install            # pinned packages from requirements.txt, then the project
```

**On the made up sample** (works straight after cloning):

```bash
make sample-run         # same as: python -m wva_donors --sample
```

This writes everything to `build/sample/`, so it never touches the real results
in `outputs/`.

**On the real data** (place the six raw files in `data/raw/`, see
[data/README.md](data/README.md)):

```bash
make run                # full run from the raw data (~60s)
make run-cached         # reuse the cleaned csvs from the last run (~15s)
```

After `pip install`, the same pipeline is also on your path as `wva-pipeline`
(`wva-pipeline --help` lists the options, including `--raw-dir` and
`--out-dir` for custom folders). `make help` lists every target.

There is also a [walkthrough notebook](notebooks/walkthrough.ipynb) that tours
the results and then steps through each stage on the made up sample, for anyone
who would rather read than run.

## Testing and quality

```bash
make install-dev        # test and lint tools, plus the pre-commit hooks
make check              # ruff lint, ruff format, mypy and pytest with coverage
```

- **Tests** (`tests/`, pytest): every stage has its own tests, from small hand
  written files that pin each data quirk (UTF-16 demographics, unquoted commas,
  placeholder dates, bouncebacks, duplicates) to full runs of the pipeline on
  the made up sample. Coverage is kept above 90%.
- **Made up sample** (`data/sample/`, built by `src/wva_donors/synthetic.py`):
  six files with the same names, columns, encodings and quirks as the real
  extracts, so the code can be tested without the private data. Numbers from
  this sample mean nothing about real donors.
- **Lint and format**: ruff. **Types**: mypy in strict mode.
- **CI** ([GitHub Actions](.github/workflows/ci.yml)): on every push and pull
  request it runs the lint and type checks, the tests on Python 3.12 and 3.13, a
  full pipeline run on the sample, and the walkthrough notebook.
- **Pre-commit hooks**: ruff on every commit, plus a guard that refuses any file
  under `data/raw/` or `data/clean/`, so real donor data can't be committed by
  accident.

## Repository layout

```
wva-donor-analysis/
├── README.md
├── pyproject.toml            package, tool settings (ruff, mypy, pytest)
├── requirements.txt          exact pinned versions for the pipeline
├── requirements-dev.txt      plus test, lint and notebook tools
├── Makefile                  make help lists every command
├── src/wva_donors/
│   ├── config.py             all fixed decisions: window, seed, features, folders
│   ├── clean.py              stage 1: cleaning
│   ├── features.py           stage 2: join, target, features
│   ├── eda.py                stage 3: charts
│   ├── model.py              stage 4: logistic + XGBoost + LightGBM + calibration + lift
│   ├── explain.py            stage 5: SHAP explanations
│   ├── rfm.py                stage 6: RFM segmentation
│   ├── survival.py           stage 7: Kaplan-Meier
│   ├── tune.py               optional: Optuna hyperparameter search (wva-tune)
│   ├── pipeline.py           runs all seven stages (the wva-pipeline command)
│   ├── synthetic.py          builds the made up sample
│   └── report.py             redraws the lift chart from metrics.json
├── tests/                    pytest suite, one file per stage
├── notebooks/
│   └── walkthrough.ipynb     guided tour of the results and the pipeline
├── data/
│   ├── README.md             the six tables and their quirks
│   ├── raw/                  real data goes here, never committed
│   ├── clean/                generated cleaned files
│   └── sample/               made up sample, safe to commit
├── outputs/
│   ├── figures/              charts from the real run (committed so they render here)
│   └── metrics.json          every headline number from the real run
└── .github/workflows/ci.yml  lint, types, tests, sample run, notebook
```

## A note on scope

An earlier version of this coursework measured the repeat rate on the full
61,016 donor base and reported close to 50%. This repository models the cleaner
41,855 donor base, after removing donors who were already regular givers, which
is the more defensible population for a "will a fresh donor come back" question.
That is why the base rate here is 40.6%.

## Data and privacy

The real World Vision Australia supporter data holds personal information and
is never in this repository. Only aggregate results (`outputs/`) are committed.
See [data/README.md](data/README.md) for the six tables and how the pipeline
handles their quirks.

## Tools

Python, pandas, scikit-learn, XGBoost, LightGBM, SHAP, lifelines, Optuna and
matplotlib, with pytest, ruff, mypy, pre-commit and GitHub Actions for testing
and quality.
