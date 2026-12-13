# Reproduce the code revision replay

## Check the saved results offline

From this folder, run the following in Bash with Python 3.10 or later.
The script checks the saved results for both streams and all five splits,
then regenerates the two summary files in a temporary directory. It requires
only the standard library. It cannot check the original records or models.

```bash
set -e
out=$(mktemp -d)
cp runs/*.json "$out/"
here="$PWD"
(cd "$out" && python3 "$here/scripts/summarize.py")
cmp results.json "$out/results.json"
cmp seeds.csv "$out/seeds.csv"
```

## Build the streams and rerun the classifiers

The upstream [reproduction kit](https://github.com/iyulab/gil-replication/tree/4e09169df6ca372d546f1ad7e47430feeafd1168/revision-claim)
provides the data transformations and baseline implementations. Read its
protocol and the data providers' terms before downloading. This example
includes aggregate outputs only. Keep the source records, free text, model
arrays and intermediate files outside your checkout.

Use Linux, Bash, curl, tar, gzip, sha256sum, Python 3.13 with venv and pip,
several GB of working space and memory, and an internet connection. The
reference used CPython 3.13.18, one BLAS thread per process and the packages
in `requirements-reference.txt`. Expect a long CPU run. The provided driver
runs one seed at a time. The recorded run used separate processes for
several seeds on the same machine.

From this folder, start a separate working directory and request the
[Chicago Food Inspections](https://data.cityofchicago.org/Health-Human-Services/Food-Inspections/4ijn-s7e5)
export in a stable order.

```bash
here="$PWD"
data=$(mktemp -d)
cd "$data"
pwd
curl -fsSL -G 'https://data.cityofchicago.org/resource/4ijn-s7e5.csv' \
  --retry 3 --retry-all-errors \
  --data-urlencode "\$where=inspection_date >= '2017-01-01T00:00:00'" \
  --data-urlencode '$order=inspection_date,inspection_id' \
  --data-urlencode '$limit=1000000' -o inspections.csv
```

Use a browser to download the [OSHA Severe Injury Reports](https://www.osha.gov/severe-injury-reports)
ZIP. The replay used [January2015toDecember2025.zip](https://www.osha.gov/sites/default/files/January2015toDecember2025.zip).
Save the archive unchanged in the working directory as `osha.zip`. In the
same shell run `bash "$here/reproduce.sh"`. It fetches the pinned upstream
source, verifies the two Python modules, builds both streams and installs
CalibRoute 0.4.0 and 0.8.0 in isolated environments. To test a release wheel,
pass its absolute path as the first argument. The last step writes
`results.json` and `seeds.csv` to the working directory. Run without Python
optimization so the checks in the scripts are active.

## Data provenance

The source exports can change. On 2026-12-12 Chicago returned 177,867
inspections instead of 175,995 in the upstream run. The upstream builder
produced 90,842 violations before July 1, 2018 and 511,977 from that date.
We kept the first 120,000 revised records.

The November 2025 OSHA snapshot used upstream was unavailable. We retained
events before December 1, 2025 from the December archive, in source order.
Of 106,827 records, 106,088 met this cutoff. The builder removed 5 duplicates.
It produced 88,245 records before January 2024 and 17,838 after the change,
92 more than the 17,746 in the original post-revision stream. That gives
72 batches per split including the final 88 records. No records were removed
to force a match. Stream digests below refer to decompressed JSON Lines.

| File or stream | SHA-256 |
|---|---|
| Chicago CSV | `53deb12337d006a94e228cb000791c3acc1a77deeb8ca294c7a4cc89e9bf2648` |
| OSHA ZIP | `460693a5c0348b14407ac567d946156b0baf35fd958559939e07534f80b6a4f9` |
| Filtered OSHA CSV | `31db566cbf4376432d230cd4144eb90ad299dc8bc907cc6ccb7396062b37607b` |
| Chicago stream | `58f6696437287440bfd5956134a324c54dc1e8b060b6293d5df164f901070742` |
| OSHA stream | `0e0c1d1dc7d7ab03985cdd9e2db001b9b120095d2f2a0afdd71bcabc766a6d36` |

## What each script measures

- `make_osha.py` applies the date cutoff using the upstream CSV reader.
- `capture.py` wraps the upstream scorer to save its calibration, holdout
  and post-revision confidence and correctness arrays. It calls the original
  classifier and frozen policies without changing their inputs or results.
- `refit.py` runs the separate R-CR retraining arm once per stream. It uses
  1,001 rows so that the upstream schedule contains the 1,000 breakpoint
  and reports only the first 1,000. Cutting the input at 1,000 would insert
  additional refits after 500.
- `paired.py` fits 0.8.0 on the same calibration predictions and routes
  unlabeled rows. It simulates feedback on the actual logged decisions.
  The explicit version mismatch and the unannounced revision are separate runs.
- `summarize.py` checks paired thresholds, holdout flag counts and the
  post-revision counts of records, acceptances, correct answers and score
  flags in each nonempty upstream bucket. It pools counts across splits.
- `diff_fit.py` is a separate regression check. Run it with Python 3.12 in
  two environments containing 0.7.0 and 0.8.0 respectively, redirect the
  two outputs to files and compare them with `cmp`. All 2,304 outputs matched
  in this run, including infeasible cases, tied scores and cost objectives.
