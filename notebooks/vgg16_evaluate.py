# Nhiem vu 3: Danh gia 2 model tren cung tap Test va ve Confusion Matrix.
import argparse

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from vgg16_common import (
    CLASSES, DEVICE, prepare_data, split_data, output_dirs,
    make_loader, build_model
)


def evaluate_model(file, name, testloader, report):
    # Checkpoint da co trong so, khong can tai lai ImageNet.
    print("\nDang danh gia", name, flush=True)
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    model.to(DEVICE)
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for i, (images, labels) in enumerate(testloader, 1):
            outputs = model(images.to(DEVICE))
            y_true.extend(labels.tolist())
            y_pred.extend(outputs.argmax(dim=1).cpu().tolist())
            if i == 1 or i % 50 == 0 or i == len(testloader):
                print(f"  Test batch {i}/{len(testloader)}", flush=True)

    labels = list(range(len(CLASSES)))
    result = {
        "Model": name,
        "Test samples": len(y_true),
        "Accuracy (%)": accuracy_score(y_true, y_pred) * 100,
        "Precision macro (%)": precision_score(y_true, y_pred, labels=labels,
                                               average="macro", zero_division=0) * 100,
        "Recall macro (%)": recall_score(y_true, y_pred, labels=labels,
                                         average="macro", zero_division=0) * 100,
        "F1 macro (%)": f1_score(y_true, y_pred, labels=labels,
                                 average="macro", zero_division=0) * 100
    }

    details = classification_report(y_true, y_pred, labels=labels,
                                    target_names=CLASSES, zero_division=0)
    print(details)
    (report / f"{name}_classification_report.txt").write_text(details, encoding="utf-8")
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
        report / f"{name}_confusion_matrix.csv"
    )
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(name + " - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(report / f"{name}_confusion_matrix.png", dpi=180)
    plt.close()
    return result


def run_evaluation(quick=False, batch_size=16):
    if batch_size < 1:
        raise ValueError("Batch size phai duong.")
    checkpoint, report, _ = output_dirs(quick)
    for name in ("vgg16_tl.pth", "vgg16_ft.pth"):
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(f"Chua co {name}. Hay chay vgg16_train.py truoc.")

    rows = prepare_data()
    _, _, test_rows = split_data(rows, quick)
    testloader = make_loader(test_rows, batch_size)
    print(f"Test: {len(test_rows)} | Device: {DEVICE}")
    if quick:
        print("QUICK MODE: chi kiem tra code; khong dung ket qua bao cao.")

    results = []
    for stage in ("tl", "ft"):
        result = evaluate_model(checkpoint / f"vgg16_{stage}.pth",
                                f"VGG16_{stage.upper()}", testloader, report)
        results.append(result)

    df = pd.DataFrame(results)
    print("\nBANG SO SANH TREN TEST SET")
    print(df.round(2).to_string(index=False))
    df.to_csv(report / "vgg16_results.csv", index=False)
    metrics = df.drop(columns="Test samples").set_index("Model")
    ax = metrics.plot(kind="bar", figsize=(10, 5), rot=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)")
    ax.set_title("VGG16: Transfer Learning vs Fine-tuning")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(report / "vgg16_comparison.png", dpi=160)
    plt.close()
    print("Da luu ket qua:", report)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    run_evaluation(args.quick, args.batch_size)
