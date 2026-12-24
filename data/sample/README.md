# Made up sample data

**Everything in this folder is synthetic.** No row comes from World Vision
Australia. It was written by `wva-sample-data` (see
`src/wva_donors/synthetic.py`) with 3,000 random donors and seed 7.

The six files copy the layout of the real extracts: the same file names,
columns and encodings, and the same quirks the cleaning code was built for
(UTF-16 demographics, unquoted commas in free text, placeholder dates,
bouncebacks, duplicates). That lets anyone run the whole pipeline, the tests
and the walkthrough notebook without the private data.

The repeat pattern is loosely shaped like the real one so the models have
something to learn, but **no number from a run on this sample says anything
about real donors**. The real results are in `outputs/metrics.json`.

To rebuild it:

```bash
make sample-data
```
