# Hand check of Level 2 descriptions

`l2_sample.csv` holds 100 random details that Level 2 replaced with a vaguer description
(gold spans, both TAB dev halves, seed 0; made by `scripts/sample_l2_handcheck.py`).
Each row gives the detail, the text around its first mention (the detail is marked ⟦ ⟧)
and the model's answer.

## How to rate

1. Copy the file to `l2_sample_<your-name>.csv` and rate only your copy. Do not look at
   anyone else's ratings until you are done: we compare raters afterwards.
2. Fill in, per row, `y`, `n` or `?` (cannot tell from the text):
   - **true**: the description is correct for this detail in this document (for example
     "a court in Sweden" for a Danish court is `n`).
   - **vaguer**: the description says less than the detail ("2004" for "15 October 2004"
     is `y`; "15/10/2004" would be `n`).
   - **fits_sentence**: the sentence still reads correctly with the description in place
     of the detail ("on 2004" is `n`).
   - **still_identifying**: the description still points to this one person or case about
     as well as the detail did (a rare job title made only slightly vaguer is `y`).
   - **note**: anything worth quoting in the report, in a few words.
3. Read the whole row; open the judgment in `data/raw/tab` (by `doc_id`) only when the
   context is not enough.

About 30–45 minutes for 100 rows.
