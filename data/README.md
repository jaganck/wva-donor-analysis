# Data

The real donor data is **not** in this repository. It is World Vision Australia
supporter data with personal information and is kept private. This folder holds
only the structure so the pipeline can run once you place the raw files in
`data/raw/`.

Want to run it without the real data? `data/sample/` holds a made up sample
with the same six files, columns and quirks. Run `make sample-run`.

## Where the files go

Put the six raw extracts in `data/raw/` with these names:

```
data/raw/One_Off_Donations.txt
data/raw/Ongoing_Commitments.txt
data/raw/Supporter_Demographics.txt
data/raw/Comms_Sent.txt
data/raw/Comms_Clicked.txt
data/raw/Portal_Engagement.txt
```

## The six tables

| Table | Grain | What it holds | Used for |
|---|---|---|---|
| One_Off_Donations | one row per gift | every one off donation: donor, date, amount, channel, product | first and second gift, the target, channel feature |
| Ongoing_Commitments | one row per regular commitment | regular (monthly) giving commitments and when they started and ended | spotting donors who were already regular givers (leakage guard) |
| Supporter_Demographics | one row per donor | age, state, postcode, Helix community segment | donor features |
| Comms_Sent | one row per message | emails and mail sent to donors | engagement context |
| Comms_Clicked | one row per click | email clicks | engagement context |
| Portal_Engagement | one row per portal event | portal registrations and logins | engagement context |

All tables join on `Deakin_Supporter_ID`.

## Known data quirks the pipeline handles

- **Supporter_Demographics is UTF-16 encoded**; the rest are Windows-1252.
- **Free text fields contain unquoted commas** (campaign names, Helix personas
  like "Healthy, Wealthy and Wise"). The donations and demographics readers
  parse by column position so no rows are lost. The ongoing and comms readers
  use a plain csv read: a row with stray commas is kept and cut to the header's
  width, and the rare row that can't be parsed at all is skipped. This touches
  under 1% of rows and does not change the donor level dates the pipeline uses.
- **Placeholder dates** (1975-11-30 in demographics, 1900-01-01 in portal) are
  turned into missing values.
- **Bounceback rows** in donations are returned mail, not gifts, and are
  dropped before any counting.

## Guard rails

- `data/raw/` and `data/clean/` are in `.gitignore`.
- A pre-commit hook refuses any file under those folders, in case one is ever
  force added.
- Runs on the made up sample write to `build/sample/`, never to `outputs/`.
