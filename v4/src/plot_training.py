

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_csv(explicit=None):
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"Khong tim thay file CSV: {path}")
        return path

    here = Path(__file__).resolve()
    candidates = [
        Path.cwd() / "results/training/training_metrics.csv",
        here.parent / "results/training/training_metrics.csv",
        here.parents[1] / "results/training/training_metrics.csv",
        Path.cwd() / "training_metrics.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Khong tim thay training_metrics.csv. "
        "Chi dinh duong dan bang --csv <duong_dan>."
    )


def read_metrics(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"File CSV rong: {csv_path}")

    data = {}
    for col in rows[0].keys():
        values = []
        for row in rows:
            try:
                values.append(float(row[col]))
            except (TypeError, ValueError):
                values.append(float("nan"))
        data[col] = values
    return data


def plot_series(ax, epochs, data, series, title, ylabel):
    for col, label in series:
        if col in data:
            ax.plot(epochs, data[col], marker="o", markersize=3, label=label)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()


def mark_best(ax, epochs, values, mode, label):
    clean = [(e, v) for e, v in zip(epochs, values) if v == v]
    if not clean:
        return None
    epoch, value = (min if mode == "min" else max)(clean, key=lambda p: p[1])
    ax.scatter([epoch], [value], s=90, zorder=5, edgecolors="black")
    # Diem tot nhat o cuoi truc thi ghi chu sang trai de khong tran khung
    near_right = epoch >= min(epochs) + 0.7 * (max(epochs) - min(epochs) or 1)
    ax.annotate(
        f"{label}: epoch {int(epoch)}, {value:.4f}",
        (epoch, value),
        textcoords="offset points",
        xytext=(-8, 8) if near_right else (8, 8),
        ha="right" if near_right else "left",
        fontsize=9,
    )
    return epoch, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=None, help="Duong dan training_metrics.csv")
    parser.add_argument("--outdir", default=None, help="Thu muc luu bieu do")
    args = parser.parse_args()

    csv_path = find_csv(args.csv)
    outdir = Path(args.outdir) if args.outdir else csv_path.parents[1] / "charts"
    outdir.mkdir(parents=True, exist_ok=True)

    data = read_metrics(csv_path)
    epochs = data.get("epoch") or list(range(1, len(next(iter(data.values()))) + 1))

    # 1. Tong hop 2x2
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    plot_series(
        axes[0][0], epochs, data,
        [("train_loss", "Train loss"), ("val_loss", "Val loss")],
        "Loss theo epoch", "Loss",
    )
    if "val_loss" in data:
        mark_best(axes[0][0], epochs, data["val_loss"], "min", "Val loss thấp nhất")

    plot_series(
        axes[0][1], epochs, data,
        [("train_obj_loss", "Train objectness"),
         ("val_obj_loss", "Val objectness"),
         ("train_box_loss", "Train box (GIoU)"),
         ("val_box_loss", "Val box (GIoU)")],
        "Objectness loss và Box loss", "Loss",
    )

    metric_series = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-score"),
        ("map50", "mAP@0.5"),
    ]
    if "accuracy" in data:
        metric_series.append(("accuracy", "Accuracy"))
    plot_series(
        axes[1][0], epochs, data, metric_series,
        "Precision / Recall / F1 / mAP@0.5", "Giá trị",
    )
    axes[1][0].set_ylim(0, 1.05)
    if "map50" in data:
        mark_best(axes[1][0], epochs, data["map50"], "max", "mAP@0.5 cao nhất")

    plot_series(
        axes[1][1], epochs, data,
        [("precision", "Precision"), ("recall", "Recall")],
        "Precision và Recall theo epoch", "Giá trị",
    )
    axes[1][1].set_ylim(0, 1.05)

    fig.suptitle("Theo dõi huấn luyện mô hình phát hiện biển số", fontsize=14)
    fig.tight_layout()
    dashboard = outdir / "00_bieu_do_tong_hop.png"
    fig.savefig(dashboard, dpi=200)
    plt.close(fig)

    # 2. Tung bieu do rieng
    singles = [
        ("01_loss.png",
         [("train_loss", "Train loss"), ("val_loss", "Val loss")],
         "Loss huấn luyện và kiểm chứng theo epoch", "Loss", None),
        ("02_obj_box_loss.png",
         [("train_obj_loss", "Train objectness"),
          ("val_obj_loss", "Val objectness"),
          ("train_box_loss", "Train box (GIoU)"),
          ("val_box_loss", "Val box (GIoU)")],
         "Objectness loss và Box loss theo epoch", "Loss", None),
        ("03_precision_recall_f1_map50.png", metric_series,
         "Precision, Recall, F1 và mAP@0.5 theo epoch", "Giá trị", (0, 1.05)),
    ]
    saved = [dashboard]
    for filename, series, title, ylabel, ylim in singles:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        plot_series(ax, epochs, data, series, title, ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        fig.tight_layout()
        path = outdir / filename
        fig.savefig(path, dpi=200)
        plt.close(fig)
        saved.append(path)

    print(f"Da doc {len(epochs)} epoch tu: {csv_path}")
    if "map50" in data:
        best_epoch = epochs[max(range(len(epochs)), key=lambda i: data["map50"][i])]
        print(f"mAP@0.5 cao nhat: {max(data['map50']):.4f} o epoch {int(best_epoch)}")
    if "val_loss" in data:
        best_epoch = epochs[min(range(len(epochs)), key=lambda i: data["val_loss"][i])]
        print(f"Val loss thap nhat: {min(data['val_loss']):.4f} o epoch {int(best_epoch)}")
    print("Da luu bieu do:")
    for path in saved:
        print(" -", path)


if __name__ == "__main__":
    main()
