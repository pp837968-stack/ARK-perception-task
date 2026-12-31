"""Reproduce the baseline, export, and square-input comparison on a training computer."""

import argparse
from pathlib import Path
import shutil
import csv
import yaml
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=Path("dataset"))
    p.add_argument("--device", default="0", help="GPU index or cpu")
    p.add_argument("--checkpoint", type=Path, help="Use existing best.pt and skip training")
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    root = args.dataset.resolve()
    args.out.mkdir(exist_ok=True, parents=True)
    data = yaml.safe_load((root / "data.yaml").read_text())
    data["path"] = str(root)
    for split in ["train", "val"]:
        assert (root / data[split]).is_dir(), f"Missing {split} images"
    config = args.out.resolve() / "data.yaml"
    config.write_text(yaml.safe_dump(data))
    if args.checkpoint:
        best = args.checkpoint
    else:
        net = YOLO("yolo11n.pt")
        net.train(
            data=str(config),
            epochs=100,
            batch=8,
            imgsz=640,
            optimizer="AdamW",
            lr0=0.001,
            patience=20,
            fliplr=0.0,
            flipud=0.0,
            mosaic=0.0,
            degrees=3.0,
            translate=0.05,
            scale=0.15,
            device=args.device,
            workers=2,
            plots=True,
            save=True,
            project=str(args.out.resolve()),
            name="meter_baseline",
        )
        best = Path(net.trainer.best)
    models = Path("models")
    models.mkdir(exist_ok=True)
    pt = models / "meter_best.pt"
    if best.resolve() != pt.resolve():
        shutil.copyfile(best, pt)
    exported = YOLO(str(pt)).export(
        format="litert",
        quantize=8,
        imgsz=640,
        data=str(config),
        split="train",
        fraction=1.0,
        batch=1,
        device="cpu",
    )
    target = models / "meter_best_int8.tflite"
    if Path(exported).resolve() != target.resolve():
        shutil.copyfile(exported, target)
    with (args.out / "comparison.csv").open("w", newline="") as file:
        table = csv.writer(file)
        table.writerow(["model", "bytes", "precision", "recall", "mAP50", "mAP50-95"])
        for path in [pt, Path(exported)]:
            box = (
                YOLO(str(path), task="detect")
                .val(
                    data=str(config), imgsz=640, batch=1, rect=False, device="cpu", plots=False
                )
                .box
            )
            table.writerow([path.name, path.stat().st_size, box.mp, box.mr, box.map50, box.map])


if __name__ == "__main__":
    main()
