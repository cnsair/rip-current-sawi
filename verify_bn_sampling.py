
import hashlib
import itertools
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader


TRAIN_IMAGES = Path("data_local/train_local/images")
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

OUT = Path("reviewer_bn_control/full_seeds42_46")
OUT.mkdir(parents=True, exist_ok=True)

paths = sorted(
    p for p in TRAIN_IMAGES.iterdir()
    if p.suffix.lower() in EXTS
)


class IndexDataset(Dataset):
    def __len__(self):
        return len(paths)

    def __getitem__(self, index):
        return index


def get_sample(batch_size, batches):
    gen = torch.Generator()
    gen.manual_seed(0)

    loader = DataLoader(
        IndexDataset(),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        generator=gen,
    )

    indices = []

    for batch in itertools.islice(iter(loader), batches):
        indices.extend(batch.tolist())

    return [paths[i].name for i in indices]


def main():
    bs2 = get_sample(2, 1600)
    bs8 = get_sample(8, 400)

    assert len(bs2) == 3200
    assert len(bs8) == 3200

    assert len(set(bs2)) == 3200
    assert len(set(bs8)) == 3200

    assert bs2 == bs8, (
        "FAILED: Calibration image sequence differs."
    )

    payload = "\n".join(bs2)

    digest = hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

    (OUT / "calibration_images.txt").write_text(
        payload,
        encoding="utf-8"
    )

    (OUT / "calibration_sha256.txt").write_text(
        digest,
        encoding="utf-8"
    )

    print("=" * 60)
    print("Training images:", len(paths))
    print("BS2 calibration images:", len(bs2))
    print("BS8 calibration images:", len(bs8))
    print("Identical image identities:", set(bs2) == set(bs8))
    print("Identical image order:", bs2 == bs8)
    print("Sample SHA256:", digest)
    print("SUCCESS: Calibration sampling verified.")
    print("=" * 60)


if __name__ == "__main__":
    main()
