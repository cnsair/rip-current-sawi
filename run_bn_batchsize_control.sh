
#!/usr/bin/env bash

set -euo pipefail

SRC="reviewer_interpolation/full_seeds42_46"
OUT="reviewer_bn_control/full_seeds42_46"

TRAIN_IMAGES="data_local/train_local/images"
TEST_IMAGES="data_local/test_local/rip_vis_val_images/images"
TEST_MASKS="data_local/test_local/rip_vis_val_images/masks"

HF_MODEL="./segformer-b2-local"

MODE="${1:-full}"

mkdir -p "$OUT/models"
mkdir -p "$OUT/ripvis"

if [[ ! -s "$OUT/calibration_images.txt" ]]; then
    echo "ERROR: Run verify_bn_sampling.py first."
    exit 1
fi

validate_csv() {

    python - "$1" "$2" <<'PY'
import csv
import sys
import math

def read_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 4349, (
        f"{path}: unexpected row count {len(rows)}"
    )

    names = {row["image"] for row in rows}

    assert len(names) == 4349, (
        f"{path}: duplicate image records"
    )

    for row in rows:
        for metric in ("recall", "f2", "miou"):
            value = float(row[metric])
            assert math.isfinite(value)
            assert 0 <= value <= 1

    return names

new_names = read_rows(sys.argv[1])
old_names = read_rows(sys.argv[2])

assert new_names == old_names, (
    "Evaluation image identities differ."
)

print("Evaluation CSV validated:", sys.argv[1])
PY
}


run_one() {

    local seed="$1"
    local arm="$2"
    local parent="$3"
    local reference="$4"

    local label="${arm}_bs2_seed${seed}"
    local work="$OUT/models/$label"
    local checkpoint="$work/model.pth"

    local csv="$OUT/ripvis/${label}_per_image.csv"
    local done="$OUT/ripvis/${label}.done"

    if [[ -f "$done" && -s "$csv" ]]; then

        validate_csv "$csv" "$reference"

        echo "Reusing completed evaluation: $label"
        return

    fi

    echo ""
    echo "=================================================="
    echo "Configuration: $arm"
    echo "Seed: $seed"
    echo "BN batch size: 2"
    echo "BN batches: 1600"
    echo "Calibration images: 3200"
    echo "Source checkpoint: $parent"
    echo "=================================================="

    if [[ ! -f "$parent" ]]; then
        echo "ERROR: Missing checkpoint: $parent"
        exit 1
    fi

    if [[ ! -f "$reference" ]]; then
        echo "ERROR: Missing BS8 reference: $reference"
        exit 1
    fi

    mkdir -p "$work"

    # Preserve the completed BS8 source checkpoint.
    cp "$parent" "$checkpoint"

    # Remove any incomplete temporary checkpoint.
    rm -f "$work/model.pth.tmp"

    # Recalibrate using the existing BN implementation.
    python -c "import runpy, torch; torch.manual_seed(0); runpy.run_path('bn_recalibrate.py', run_name='__main__')" \
        --wise-dir "$work" \
        --pattern model.pth \
        --train-images "$TRAIN_IMAGES" \
        --batches 1600 \
        --batch-size 2 \
        --seed 0 \
        --force

    # Run cross-dataset evaluation.
    EVAL_IMAGES="$TEST_IMAGES" \
    EVAL_MASKS="$TEST_MASKS" \
    EVAL_RESULTS="$OUT/ripvis" \
    python evaluate_test_set.py \
        --family segformer \
        --checkpoint "$checkpoint" \
        --segformer-path "$HF_MODEL" \
        --label "$label"

    # Verify against the original BS8 evaluation.
    validate_csv "$csv" "$reference"

    touch "$done"

    echo "Completed: $label"
}


run_dense() {

    local seed="$1"

    run_one "$seed" "dense" \
        "$SRC/models/dense_matched_bn_seed${seed}/model.pth" \
        "$SRC/ripvis/dense_matched_bn_seed${seed}_per_image.csv"
}


run_seed() {

    local seed="$1"

    run_dense "$seed"

    run_one "$seed" "sawi_a010" \
        "$SRC/models/sawi_a010_seed${seed}/segformer_b2_wise_a010.pth" \
        "$SRC/ripvis/sawi_a010_seed${seed}_per_image.csv"

    run_one "$seed" "sawi_a070" \
        "$SRC/models/sawi_a070_seed${seed}/segformer_b2_wise_a070.pth" \
        "$SRC/ripvis/sawi_a070_seed${seed}_per_image.csv"

}


case "$MODE" in

    pilot)

        run_dense 42

        echo "Pilot experiment completed."

        ;;

    full)

        for seed in 42 43 44 45 46; do
            run_seed "$seed"
        done

        echo "All 15 BN batch-size evaluations completed."

        ;;

    *)

        echo "Usage: bash $0 [pilot|full]"
        exit 1

        ;;

esac
