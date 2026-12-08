import argparse
import gc
import json
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, set_seed

from src.dataset import (
    MultiTaskDataset,
    DynamicPaddingCollator,
    deduplicate_dataframe,
)
from src.losses import JointMultiTaskLoss
from src.metrics import print_evaluation_summary
from src.model import BaMiBERT
from src.trainer import (
    build_optimizer_and_scheduler,
    create_joint_stratified_groups,
    Trainer,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình đa nhiệm BaMiBERT")

    # Dữ liệu
    parser.add_argument("--train_path", type=str, default="data/train/train.csv", help="Đường dẫn file train.csv")
    parser.add_argument("--valid_path", type=str, default="data/valid/valid.csv", help="Đường dẫn file valid.csv")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Thư mục lưu weights và metrics")
    parser.add_argument("--dedup", action="store_true", default=True, help="Khử trùng lặp bình luận trước khi huấn luyện")

    # Mô hình
    parser.add_argument("--model_name", type=str, default="Qualcomm-AI-Research/BamiBERT", help="Tên backbone pre-trained HuggingFace")
    parser.add_argument("--num_fusion_layers", type=int, default=4, help="Số tầng cuối lấy đặc trưng (Feature Fusion)")
    parser.add_argument("--num_dropout_samples", type=int, default=5, help="Số luồng Multi-Sample Dropout")
    parser.add_argument("--dropout_rate", type=float, default=0.2, help="Tỷ lệ dropout")
    parser.add_argument("--max_length", type=int, default=256, help="Chiều dài tối đa của câu sau khi tokenize")

    # Huấn luyện
    parser.add_argument("--n_folds", type=int, default=5, help="Số fold K-Fold Cross-Validation (đặt 1 để chạy Single Holdout)")
    parser.add_argument("--no_resume", action="store_true", help="Bỏ qua checkpoint cũ và huấn luyện lại từ đầu")
    parser.add_argument("--batch_size", type=int, default=32, help="Kích thước lô (batch size)")
    parser.add_argument("--epochs", type=int, default=6, help="Số epoch tối đa")
    parser.add_argument("--lr_backbone", type=float, default=2e-5, help="Learning rate cho Transformer Encoder")
    parser.add_argument("--lr_heads", type=float, default=1e-4, help="Learning rate cho Classification Heads & Pooling")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Hệ số suy giảm trọng số")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Tỷ lệ warmup")
    parser.add_argument("--patience", type=int, default=3, help="Số epoch không cải thiện trước khi dừng sớm")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    # Loss parameters
    parser.add_argument("--tau", type=float, default=1.0, help="Hệ số hiệu chỉnh Logit Adjustment cho Toxicity")
    parser.add_argument("--label_smoothing", type=float, default=0.1, help="Hệ số làm mịn nhãn cho Sentiment")
    parser.add_argument("--weight_sent", type=float, default=1.0, help="Trọng số loss Sentiment")
    parser.add_argument("--weight_tox", type=float, default=1.0, help="Trọng số loss Toxicity")

    return parser.parse_args()


def train_split(
    args,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    tokenizer,
    collator,
    device: torch.device,
    output_dir: str,
    fold_seed: int,
):
    resume = not args.no_resume
    done_path = os.path.join(output_dir, "fold_done.json")
    best_model_path = os.path.join(output_dir, "best_model.pt")
    best_metrics_path = os.path.join(output_dir, "best_metrics.json")

    if resume and os.path.exists(done_path) and os.path.exists(best_model_path):
        print(f"[Resume] Đã hoàn tất tại {output_dir} → bỏ qua không cần nạp lại model.")
        with open(best_metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    set_seed(fold_seed)

    tox_counts = train_df["Toxicity"].astype(int).value_counts().to_dict()
    tox_freqs = [tox_counts.get(i, 1) for i in range(4)]
    print(f"Train: {len(train_df)}, Valid: {len(valid_df)} | Tần suất Toxicity (0->3): {tox_freqs}")

    train_dataset = MultiTaskDataset(df=train_df, tokenizer=tokenizer, max_length=args.max_length)
    valid_dataset = MultiTaskDataset(df=valid_df, tokenizer=tokenizer, max_length=args.max_length)

    num_workers = 2 if device.type == "cuda" else 0
    loader_kwargs = dict(
        batch_size=args.batch_size,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(valid_dataset, shuffle=False, **loader_kwargs)

    model = BaMiBERT(
        model_name=args.model_name,
        num_sentiment_classes=3,
        num_toxicity_classes=4,
        num_fusion_layers=args.num_fusion_layers,
        num_dropout_samples=args.num_dropout_samples,
        dropout_rate=args.dropout_rate,
        pretrained=True,
    )

    criterion = JointMultiTaskLoss(
        toxicity_class_frequencies=tox_freqs,
        tau_toxicity=args.tau,
        epsilon_sentiment=args.label_smoothing,
        weight_sentiment=args.weight_sent,
        weight_toxicity=args.weight_tox,
    )

    total_training_steps = len(train_loader) * args.epochs
    optimizer, scheduler = build_optimizer_and_scheduler(
        model=model,
        total_training_steps=total_training_steps,
        lr_backbone=args.lr_backbone,
        lr_heads=args.lr_heads,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
    )

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        output_dir=output_dir,
        max_grad_norm=1.0,
        use_amp=True,
        patience=args.patience,
    )

    metrics = trainer.fit(train_loader, valid_loader, epochs=args.epochs, resume=resume)

    del model, optimizer, scheduler, trainer, train_loader, valid_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return metrics


def aggregate_kfold_metrics(fold_metrics: list) -> dict:
    summary = {}
    for k, v in fold_metrics[0].items():
        if isinstance(v, (int, float)):
            summary[k] = float(np.mean([m[k] for m in fold_metrics]))
        elif isinstance(v, list):
            summary[k] = np.sum([np.array(m[k]) for m in fold_metrics], axis=0).tolist()
    summary["n_folds"] = len(fold_metrics)
    summary["per_fold_composite_scores"] = [m["composite_score"] for m in fold_metrics]
    return summary


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== KHỞI CHẠY HUẤN LUYỆN BAMIBERT ===")
    print(f"Thiết bị: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Backbone: {args.model_name}")
    print(f"Chế độ:   {'K-Fold (' + str(args.n_folds) + ' folds)' if args.n_folds > 1 else 'Single Holdout'}")
    print(f"Output:   {args.output_dir} (Auto-Resume: {not args.no_resume})")

    print("\n[1/3] Đang đọc dữ liệu...")
    train_df = pd.read_csv(args.train_path)
    valid_df = pd.read_csv(args.valid_path)
    print(f"Train samples: {len(train_df)}, Valid samples: {len(valid_df)}")

    print("\n[2/3] Khởi tạo Tokenizer & Dynamic Padding Collator...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collator = DynamicPaddingCollator(tokenizer=tokenizer)

    print("\n[3/3] Bắt đầu quá trình huấn luyện & kiểm định...")
    if args.n_folds <= 1:
        if args.dedup:
            train_df = deduplicate_dataframe(train_df, text_col="Comment")
        train_split(
            args=args,
            train_df=train_df,
            valid_df=valid_df,
            tokenizer=tokenizer,
            collator=collator,
            device=device,
            output_dir=args.output_dir,
            fold_seed=args.seed,
        )
        return

    # K-Fold Cross-Validation trên toàn bộ (Train + Valid), giữ nguyên tập Challenge hoàn toàn độc lập
    full_df = pd.concat([train_df, valid_df], ignore_index=True)
    if args.dedup:
        print("Áp dụng khử trùng lặp trước khi chia K-Fold (Pre-split Deduplication)...")
        full_df = deduplicate_dataframe(full_df, text_col="Comment")

    strat_labels = create_joint_stratified_groups(full_df, min_count=args.n_folds)
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)

    fold_metrics = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(full_df, strat_labels), start=1):
        print("\n" + "#" * 65)
        print(f" FOLD {fold_idx}/{args.n_folds} ")
        print("#" * 65)
        fold_dir = os.path.join(args.output_dir, f"fold_{fold_idx}")
        fold_train_df = full_df.iloc[train_idx].reset_index(drop=True)
        fold_val_df = full_df.iloc[val_idx].reset_index(drop=True)

        metrics = train_split(
            args=args,
            train_df=fold_train_df,
            valid_df=fold_val_df,
            tokenizer=tokenizer,
            collator=collator,
            device=device,
            output_dir=fold_dir,
            fold_seed=args.seed + fold_idx - 1,
        )
        fold_metrics.append(metrics)

    summary = aggregate_kfold_metrics(fold_metrics)
    print("\n" + "#" * 65)
    print_evaluation_summary(summary, title=f"K-FOLD ({args.n_folds} FOLDS) MEAN VALIDATION METRICS")
    print(f"Per-fold Composite F1: {[round(s, 4) for s in summary['per_fold_composite_scores']]}")
    Trainer._atomic_save_json(summary, os.path.join(args.output_dir, "best_metrics.json"))


if __name__ == "__main__":
    main()
