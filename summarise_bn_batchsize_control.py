
import csv
import math
import statistics
from pathlib import Path

from scipy.stats import t


SRC = Path(
    "reviewer_interpolation/full_seeds42_46"
)

OUT = Path(
    "reviewer_bn_control/full_seeds42_46"
)

SEEDS = [42, 43, 44, 45, 46]

METRICS = [
    "miou", "iou", "dice", "recall",
    "precision", "f2", "biou", "aacc", "macc"
]

ARMS = {
    "dense": "dense_matched_bn",
    "sawi_a010": "sawi_a010",
    "sawi_a070": "sawi_a070",
}


def read_scores(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 4349, (
        f"Invalid row count: {path}"
    )

    names = {r["image"] for r in rows}

    assert len(names) == 4349, (
        f"Duplicate images: {path}"
    )

    scores = {}

    for metric in METRICS:
        values = [float(r[metric]) for r in rows]

        assert all(
            math.isfinite(v) and 0 <= v <= 1
            for v in values
        )

        scores[metric] = statistics.fmean(values)

    return names, scores


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)


per_run = []
spread = []
paired = []

for arm, reference_arm in ARMS.items():

    scores = {2: {}, 8: {}}

    for seed in SEEDS:

        new_label = f"{arm}_bs2_seed{seed}"
        old_label = f"{reference_arm}_seed{seed}"

        assert (
            OUT / "ripvis" / f"{new_label}.done"
        ).exists(), f"Incomplete evaluation: {new_label}"

        assert (
            SRC / "ripvis" / f"{old_label}.done"
        ).exists(), f"Incomplete reference: {old_label}"

        names2, result2 = read_scores(
            OUT / "ripvis" /
            f"{new_label}_per_image.csv"
        )

        names8, result8 = read_scores(
            SRC / "ripvis" /
            f"{old_label}_per_image.csv"
        )

        assert names2 == names8, (
            f"Image mismatch: {arm}, seed {seed}"
        )

        scores[2][seed] = result2
        scores[8][seed] = result8

        for bs, result in [(2, result2), (8, result8)]:

            per_run.append({
                "arm": arm,
                "batch_size": bs,
                "seed": seed,
                **result
            })

    for bs in (2, 8):

        for metric in METRICS:

            values = [
                scores[bs][seed][metric]
                for seed in SEEDS
            ]

            spread.append({
                "arm": arm,
                "batch_size": bs,
                "metric": metric,
                "n": len(values),
                "mean": statistics.fmean(values),
                "min": min(values),
                "max": max(values),
                "range_pp": 100 * (
                    max(values) - min(values)
                ),
                "sd_pp": 100 * statistics.stdev(values)
            })

    for metric in METRICS:

        differences = [
            100 * (
                scores[2][seed][metric]
                - scores[8][seed][metric]
            )
            for seed in SEEDS
        ]

        n = len(differences)

        mean = statistics.fmean(differences)

        sd = statistics.stdev(differences)

        radius = (
            t.ppf(0.975, n - 1)
            * sd
            / math.sqrt(n)
        )

        paired.append({
            "arm": arm,
            "contrast": "BS2 - BS8",
            "metric": metric,
            "n": n,
            "mean_difference_pp": mean,
            "sd_difference_pp": sd,
            "mean_absolute_difference_pp":
                statistics.fmean(
                    abs(v) for v in differences
                ),
            "max_absolute_difference_pp":
                max(abs(v) for v in differences),
            "ci95_lo_pp": mean - radius,
            "ci95_hi_pp": mean + radius,
        })


write_csv(OUT / "per_run.csv", per_run)
write_csv(OUT / "spread.csv", spread)
write_csv(OUT / "paired_effects.csv", paired)

print("=" * 85)
print("BN BATCH-SIZE SENSITIVITY")
print("=" * 85)

for row in spread:

    if row["metric"] == "recall":

        print(
            f"{row['arm']:12s} "
            f"BS={row['batch_size']}  "
            f"Recall={row['mean']:.6f}  "
            f"Range={row['range_pp']:.6f} pp  "
            f"SD={row['sd_pp']:.6f} pp"
        )

print("=" * 85)
print("PAIRED EFFECTS: BS2 MINUS BS8")
print("=" * 85)

for row in paired:

    if row["metric"] in ("recall", "f2", "miou"):

        print(
            f"{row['arm']:12s} "
            f"{row['metric']:8s} "
            f"Delta={row['mean_difference_pp']:+.6f} pp "
            f"95% CI=["
            f"{row['ci95_lo_pp']:+.6f}, "
            f"{row['ci95_hi_pp']:+.6f}]"
        )

print("=" * 85)
print("Completed. Results saved to:", OUT)
