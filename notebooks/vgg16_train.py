# Nhiem vu 2: Transfer Learning va Fine-tuning VGG16.
import argparse
import time
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from vgg16_common import (
    DEVICE, prepare_data, split_data, save_split, output_dirs,
    make_loader, build_model, enable_fine_tuning, count_params, set_seed
)


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for i, (images, labels) in enumerate(loader, 1):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if training:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            n = labels.size(0)
            total_loss += loss.item() * n
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += n
            if training and (i == 1 or i % 50 == 0 or i == len(loader)):
                print(f"  Batch {i}/{len(loader)} | Loss: {loss.item():.4f}",
                      flush=True)

    return total_loss / total, 100 * correct / total


def train_stage(model, optimizer, trainloader, valloader, epochs,
                name, checkpoint, log_dir, report):
    criterion = nn.CrossEntropyLoss()
    writer = SummaryWriter(str(log_dir / name))
    history = []
    best_acc = -1.0

    try:
        for epoch in range(1, epochs + 1):
            start = time.time()
            print(f"\n{name} | Epoch {epoch}/{epochs}", flush=True)
            train_loss, train_acc = run_epoch(
                model, trainloader, criterion, optimizer
            )
            val_loss, val_acc = run_epoch(model, valloader, criterion)
            record = {
                "epoch": epoch, "train_loss": train_loss,
                "val_loss": val_loss, "train_acc": train_acc, "val_acc": val_acc
            }
            history.append(record)

            writer.add_scalar("Loss/Train", train_loss, epoch)
            writer.add_scalar("Loss/Validation", val_loss, epoch)
            writer.add_scalar("Accuracy/Train", train_acc, epoch)
            writer.add_scalar("Accuracy/Validation", val_acc, epoch)
            writer.flush()

            # Chi dung Validation de chon Best Model, KHONG dung Test.
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), checkpoint)
                print("Da luu Best Model!")

            pd.DataFrame(history).to_csv(report / f"{name}_history.csv", index=False)
            print(f"Train Loss: {train_loss:.4f} | Accuracy: {train_acc:.2f}%")
            print(f"Val Loss:   {val_loss:.4f} | Accuracy: {val_acc:.2f}%")
            print(f"Time: {time.time() - start:.1f}s", flush=True)
    finally:
        writer.close()

    print(f"{name} Best Val Accuracy: {best_acc:.2f}%")
    return pd.DataFrame(history)


def plot_history(tl, ft, report):
    for metric, title in [("loss", "Loss"), ("acc", "Accuracy (%)")]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for name, df in [("TL", tl), ("FT", ft)]:
            ax.plot(df["epoch"], df[f"train_{metric}"], marker="o",
                    label=f"{name} Train")
            ax.plot(df["epoch"], df[f"val_{metric}"], marker="s",
                    label=f"{name} Validation")
        ax.set_xlabel("Epoch within stage")
        ax.set_ylabel(title)
        ax.set_title(f"VGG16 - {title}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        suffix = "loss" if metric == "loss" else "accuracy"
        fig.savefig(report / f"vgg16_{suffix}.png", dpi=160)
        plt.close(fig)


def run_training(quick=False, epochs=None, batch_size=16, lr_tl=0.001, lr_ft=0.0001):
    if epochs is None:
        epochs = 1 if quick else 5
    if epochs < 1 or batch_size < 1 or lr_tl <= 0 or lr_ft <= 0:
        raise ValueError("Epoch, batch size va learning rate phai duong.")

    set_seed()
    checkpoint, report, runs = output_dirs(quick)
    log_dir = runs / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    rows = prepare_data()
    splits = split_data(rows, quick)
    save_split(report / "vgg16_split.csv", splits)
    train_rows, val_rows, _ = splits

    print("Device:", DEVICE)
    print(f"Train: {len(train_rows)} | Validation: {len(val_rows)}")
    print(f"Epoch moi giai doan: {epochs} | Batch size: {batch_size}")
    print(f"LR TL: {lr_tl} | LR FT: {lr_ft}")
    if quick:
        print("QUICK MODE: chi kiem tra code; khong dung ket qua bao cao.")
    if DEVICE.type == "cpu":
        print("CANH BAO: VGG16 224x224 chay CPU rat cham.", flush=True)

    trainloader = make_loader(train_rows, batch_size, shuffle=True)
    valloader = make_loader(val_rows, batch_size)

    # Giai doan 1: Transfer Learning
    model = build_model(pretrained=True).to(DEVICE)
    print("\nTRANSFER LEARNING | Trainable:", count_params(model)[1])
    optimizer = optim.Adam(model.classifier[6].parameters(), lr=lr_tl)
    tl = train_stage(
        model, optimizer, trainloader, valloader, epochs, "vgg16_tl",
        checkpoint / "vgg16_tl.pth", log_dir, report
    )
    del optimizer

    # Giai doan 2: tiep tuc tu Best Model TL, mo block 5.
    model.load_state_dict(torch.load(checkpoint / "vgg16_tl.pth",
                                     map_location="cpu", weights_only=True))
    enable_fine_tuning(model)
    print("\nFINE-TUNING | Trainable:", count_params(model)[1])
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr_ft
    )
    ft = train_stage(
        model, optimizer, trainloader, valloader, epochs, "vgg16_ft",
        checkpoint / "vgg16_ft.pth", log_dir, report
    )

    plot_history(tl, ft, report)
    pd.DataFrame([{
        "seed": 42, "quick": quick, "epochs_per_stage": epochs,
        "batch_size": batch_size, "lr_tl": lr_tl, "lr_ft": lr_ft,
        "train_samples": len(train_rows), "validation_samples": len(val_rows),
        "test_samples": len(splits[2]), "optimizer": "Adam"
    }]).to_csv(report / "vgg16_config.csv", index=False)
    print("\nHoan thanh huan luyen. Checkpoint:", checkpoint)
    print("TensorBoard:", log_dir)
    return tl, ft


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-tl", type=float, default=0.001)
    parser.add_argument("--lr-ft", type=float, default=0.0001)
    args = parser.parse_args()
    run_training(args.quick, args.epochs, args.batch_size, args.lr_tl, args.lr_ft)
