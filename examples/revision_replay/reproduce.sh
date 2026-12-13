#!/usr/bin/env bash
# Start in an empty work directory with inspections.csv and osha.zip.
# An optional first argument supplies a local 0.8.0 wheel.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
here=$(cd "$(dirname "$0")" && pwd)
test -s inspections.csv && test -s osha.zip || { echo "Missing inspections.csv or osha.zip" >&2; exit 1; }
ref=4e09169df6ca372d546f1ad7e47430feeafd1168
mkdir -p kit
curl -fsSL "https://codeload.github.com/iyulab/gil-replication/tar.gz/$ref" -o kit.tgz
tar -xzf kit.tgz --strip-components=2 -C kit "gil-replication-$ref/revision-claim"
sha256sum -c <<'HASH'
786d934d6af78053392b63007ad45826c0cdd593eba212ef6a7ce9e4c592ef24  kit/build_world.py
241f02500784de20079420c88c3e0304f27f84989ae8ae8ce16437e844b94c11  kit/neighbors.py
HASH
python3.13 -m venv reference
python3.13 -m venv candidate
refpy=reference/bin/python
newpy=candidate/bin/python
"$refpy" -m pip install -r "$here/requirements-reference.txt"
"$newpy" -m pip install numpy==2.5.4 "${1:-calibroute-ai==0.8.0}"
"$refpy" "$here"/scripts/make_osha.py
"$refpy" kit/build_world.py osha osha_nov.csv --out osha.stream.jsonl.gz >osha_build.log
"$refpy" kit/build_world.py chicago inspections.csv --min-inspections 175995 --out chicago.stream.jsonl.gz >chicago_build.log
sha256sum inspections.csv osha.zip osha_nov.csv
for world in chicago osha; do
    echo "$world stream (decompressed)"
    gzip -dc "$world.stream.jsonl.gz" | sha256sum
done
for world in chicago osha; do
    "$refpy" "$here"/scripts/refit.py "$world"
    for seed in 0 1 2 3 4; do
        "$refpy" "$here"/scripts/capture.py "$world" "$seed"
        "$newpy" "$here"/scripts/paired.py "$world" "$seed"
    done
done
"$newpy" "$here"/scripts/summarize.py
test -s seeds.csv && test -s results.json
