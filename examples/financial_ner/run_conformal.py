"""Replay the checked-in encoder scores without retraining or downloads."""

from pathlib import Path

from calibroute import conformal_sets
from calibroute.io import read_records


def main():
    rows = read_records(Path(__file__).with_name("encoder_seed42.csv"), require_id=True)
    calibration = [row for row in rows if row.domain == "fin_valid"]
    print("Domain        Covered    Coverage   Empty   Singleton   Both")
    for domain in sorted({row.domain for row in rows} - {"fin_valid"}):
        batch = [row for row in rows if row.domain == domain]
        report = conformal_sets(calibration, batch, alpha=0.1)
        stats = report["summary"]
        print(
            f"{domain:<13} {stats['covered']:3}/{stats['count']}    "
            f"{stats['labeled_coverage']:7.2%} {stats['empty']:7} "
            f"{stats['singleton']:11} {stats['both']:6}"
        )


if __name__ == "__main__":
    main()
