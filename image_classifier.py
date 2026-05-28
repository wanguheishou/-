import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from image_models import build_model


MODEL_CHOICES = ["resnet18", "vgg16", "vit"]


def get_transforms(image_size):
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    return train_transform, eval_transform


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transform, eval_transform = get_transforms(args.image_size)

    train_dataset = datasets.ImageFolder(args.train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(args.val_dir, transform=eval_transform)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = build_model(
        args.model,
        num_classes=len(train_dataset.classes),
        image_size=args.image_size,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_acc = 0.0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / f"best_{args.model}.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:03d}/{args.epochs} model={args.model} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            checkpoint = {
                "model_name": args.model,
                "model_state": model.state_dict(),
                "classes": train_dataset.classes,
                "image_size": args.image_size,
            }
            torch.save(checkpoint, checkpoint_path)

    print(f"Best validation accuracy: {best_acc:.4f}")
    print(f"Saved model: {checkpoint_path}")


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    classes = checkpoint["classes"]
    image_size = checkpoint.get("image_size", args.image_size)
    model_name = args.model or checkpoint.get("model_name", "resnet18")

    model = build_model(
        model_name,
        num_classes=len(classes),
        image_size=image_size,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    _, eval_transform = get_transforms(image_size)
    image = Image.open(args.image).convert("RGB")
    tensor = eval_transform(image).unsqueeze(0).to(device)
    probs = torch.softmax(model(tensor), dim=1)[0]

    top_probs, top_indices = torch.topk(probs, k=min(args.top_k, len(classes)))
    for prob, index in zip(top_probs.tolist(), top_indices.tolist()):
        print(f"{classes[index]}: {prob:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and use ResNet18, VGG16, or ViT image classifiers."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train on ImageFolder datasets.")
    train_parser.add_argument("--train-dir", type=Path, required=True)
    train_parser.add_argument("--val-dir", type=Path, required=True)
    train_parser.add_argument("--model", choices=MODEL_CHOICES, default="resnet18")
    train_parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--image-size", type=int, default=224)
    train_parser.add_argument("--lr", type=float, default=1e-3)
    train_parser.add_argument("--weight-decay", type=float, default=1e-4)
    train_parser.add_argument("--num-workers", type=int, default=2)

    predict_parser = subparsers.add_parser("predict", help="Predict one image.")
    predict_parser.add_argument("--checkpoint", type=Path, required=True)
    predict_parser.add_argument("--image", type=Path, required=True)
    predict_parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default=None,
        help="Optional for old checkpoints without model metadata.",
    )
    predict_parser.add_argument("--image-size", type=int, default=224)
    predict_parser.add_argument("--top-k", type=int, default=3)

    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "predict":
        predict(args)


if __name__ == "__main__":
    main()
