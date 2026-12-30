# Nhiem vu 1: Phan tich du lieu va kien truc VGG16.
import argparse
from collections import Counter

import matplotlib.pyplot as plt
from PIL import Image
from torchvision import models

from vgg16_common import (
    DATA, CLASSES, prepare_data, split_data, save_split,
    output_dirs, build_model, enable_fine_tuning, count_params, set_seed
)


def run_analysis(quick=False):
    set_seed()
    _, report, _ = output_dirs(quick)
    rows = prepare_data()
    splits = split_data(rows, quick)
    save_split(report / "vgg16_split.csv", splits)

    print("Tong so anh co nhan:", len(rows))
    counts = Counter(label for _, label in rows)
    for label in CLASSES:
        print(f"{label:12}: {counts[label]}")
    for name, items in zip(("Train", "Validation", "Test"), splits):
        print(f"{name}: {len(items)}")

    # Hien thi 1 anh mau moi lop.
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for ax, label in zip(axes.flat, CLASSES):
        image_id = next(i for i, y in rows if y == label)
        with Image.open(DATA / "train" / f"{image_id}.png") as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle("CIFAR-10: 10 classes")
    fig.tight_layout()
    fig.savefig(report / "vgg16_data_samples.png", dpi=160)
    plt.close(fig)

    # VGG16 goc: classifier co 1000 dau ra.
    # weights=None chi dung de xem kien truc goc (khong can tai weights o day).
    original = models.vgg16(weights=None)
    print("\nVGG16 NGUYEN BAN:")
    print(original)
    print("Tong tham so goc:", count_params(original)[0])
    del original

    # Model thuc te dung pretrained ImageNet.
    model = build_model(pretrained=True)
    total, tl = count_params(model)
    print("\nClassifier moi:", model.classifier[6])
    print("Tong tham so sau khi sua:", total)
    print("Tham so duoc hoc (TL):", tl)
    enable_fine_tuning(model)
    _, ft = count_params(model)
    print("Tham so duoc hoc (FT):", ft)
    print("Cac lop duoc hoc khi FT:")
    trainable_names = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name)
            trainable_names.append(name)

    with (report / "vgg16_architecture.txt").open("w", encoding="utf-8") as f:
        f.write(str(model) + "\n\n")
        f.write(f"Total: {total}\nTL trainable: {tl}\nFT trainable: {ft}\n")
        f.write("\n".join(trainable_names))
    print("\nDa luu ket qua:", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run_analysis(args.quick)
