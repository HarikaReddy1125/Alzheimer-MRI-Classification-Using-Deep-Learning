import os
import time
import copy
import random

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score
)


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = "dataset_preprocessed"

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")

MODEL_FILE = "alzheimer_resnet18_final.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 16

NUM_CLASSES = 3
NUM_EPOCHS = 30

LEARNING_RATE = 0.00005
WEIGHT_DECAY = 1e-4

VALIDATION_SIZE = 0.20

PATIENCE = 7

RANDOM_SEED = 42

CLASS_NAMES = [
    "Alzheimers",
    "MCI",
    "Normal"
]


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("🧠 ALZHEIMER MRI 3-CLASS CLASSIFICATION")
print("🚀 FINAL RESNET18 TRANSFER LEARNING")
print("=" * 70)

print()
print(f"Using device: {device}")


# ============================================================
# TRANSFORMS
# ============================================================

# Training augmentation
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(
        degrees=10
    ),

    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Validation / Test transform
eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# LOAD DATASETS
# ============================================================

print()
print("📂 Loading datasets...")

# Dataset with training augmentation
full_train_aug = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

# Dataset without augmentation
full_train_eval = datasets.ImageFolder(
    TRAIN_DIR,
    transform=eval_transform
)

# Independent test dataset
test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=eval_transform
)


# ============================================================
# CLASS MAPPING
# ============================================================

print()
print("📌 CLASS MAPPING")

for class_index, class_name in enumerate(
    full_train_aug.classes
):
    print(
        f"{class_index} → {class_name}"
    )


if full_train_aug.class_to_idx != test_dataset.class_to_idx:

    raise RuntimeError(
        "❌ Train/Test class mapping is different!"
    )

print()
print("✅ Train/Test class mapping is identical.")


# ============================================================
# CHECK EXPECTED CLASSES
# ============================================================

if full_train_aug.classes != CLASS_NAMES:

    print()
    print("⚠️ WARNING")
    print(
        "Expected classes:",
        CLASS_NAMES
    )
    print(
        "Found classes:",
        full_train_aug.classes
    )

    raise RuntimeError(
        "Class names are not what the training script expects."
    )


# ============================================================
# DATASET INFORMATION
# ============================================================

print()
print("📊 DATASET INFORMATION")

print(
    f"Training images: {len(full_train_aug)}"
)

print(
    f"Testing images : {len(test_dataset)}"
)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print()
print("Training class distribution:")

train_targets = np.array(
    full_train_aug.targets
)

for class_index, class_name in enumerate(
    full_train_aug.classes
):

    count = np.sum(
        train_targets == class_index
    )

    print(
        f"{class_name}: {count}"
    )


print()
print("Testing class distribution:")

test_targets = np.array(
    test_dataset.targets
)

for class_index, class_name in enumerate(
    test_dataset.classes
):

    count = np.sum(
        test_targets == class_index
    )

    print(
        f"{class_name}: {count}"
    )


# ============================================================
# STRATIFIED VALIDATION SPLIT
# ============================================================

print()
print("✂️ Creating stratified validation split...")

indices = np.arange(
    len(full_train_aug)
)

labels = train_targets

train_indices, val_indices = train_test_split(
    indices,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_SEED,
    stratify=labels
)


print(
    f"Training samples  : {len(train_indices)}"
)

print(
    f"Validation samples: {len(val_indices)}"
)

print(
    f"Testing samples   : {len(test_dataset)}"
)


# ============================================================
# CREATE SUBSETS
# ============================================================

train_dataset = Subset(
    full_train_aug,
    train_indices
)

val_dataset = Subset(
    full_train_eval,
    val_indices
)


# ============================================================
# DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# LOAD PRETRAINED RESNET18
# ============================================================

print()
print("🧠 Loading pretrained ResNet18...")

try:

    weights = models.ResNet18_Weights.DEFAULT

    model = models.resnet18(
        weights=weights
    )

except Exception:

    print(
        "⚠️ Could not load pretrained weights."
    )

    print(
        "Loading ResNet18 without pretrained weights."
    )

    model = models.resnet18(
        weights=None
    )


# ============================================================
# REPLACE FINAL CLASSIFIER
# ============================================================

num_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Dropout(p=0.30),
    nn.Linear(
        num_features,
        NUM_CLASSES
    )
)


model = model.to(device)


print("✅ ResNet18 loaded.")
print(
    f"Final output classes: {NUM_CLASSES}"
)


# ============================================================
# LOSS FUNCTION
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3
)


# ============================================================
# TRAINING STORAGE
# ============================================================

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []

best_val_accuracy = 0.0

best_model_weights = copy.deepcopy(
    model.state_dict()
)

epochs_without_improvement = 0


# ============================================================
# TRAINING
# ============================================================

print()
print("=" * 70)
print("🚀 STARTING TRAINING")
print("=" * 70)

start_time = time.time()


for epoch in range(NUM_EPOCHS):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels_batch in train_loader:

        images = images.to(device)
        labels_batch = labels_batch.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels_batch
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item() *
            images.size(0)
        )

        _, predicted = torch.max(
            outputs,
            1
        )

        total += labels_batch.size(0)

        correct += (
            predicted == labels_batch
        ).sum().item()


    train_loss = (
        running_loss / len(train_dataset)
    )

    train_accuracy = (
        100.0 * correct / total
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    val_running_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels_batch in val_loader:

            images = images.to(device)
            labels_batch = labels_batch.to(device)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels_batch
            )

            val_running_loss += (
                loss.item() *
                images.size(0)
            )

            _, predicted = torch.max(
                outputs,
                1
            )

            val_total += labels_batch.size(0)

            val_correct += (
                predicted == labels_batch
            ).sum().item()


    val_loss = (
        val_running_loss / len(val_dataset)
    )

    val_accuracy = (
        100.0 * val_correct / val_total
    )


    # --------------------------------------------------------
    # STORE HISTORY
    # --------------------------------------------------------

    train_losses.append(
        train_loss
    )

    val_losses.append(
        val_loss
    )

    train_accuracies.append(
        train_accuracy
    )

    val_accuracies.append(
        val_accuracy
    )


    # --------------------------------------------------------
    # LR SCHEDULER
    # --------------------------------------------------------

    scheduler.step(val_loss)

    current_lr = optimizer.param_groups[0]["lr"]


    # --------------------------------------------------------
    # PRINT
    # --------------------------------------------------------

    print(
        f"Epoch [{epoch + 1:02d}/{NUM_EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy:.2f}% | "
        f"LR: {current_lr:.7f}"
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        best_model_weights = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            {
                "model_state_dict":
                    best_model_weights,

                "class_names":
                    CLASS_NAMES,

                "image_size":
                    IMAGE_SIZE
            },
            MODEL_FILE
        )

        epochs_without_improvement = 0

        print(
            f"⭐ Best model saved! "
            f"Validation Accuracy: "
            f"{val_accuracy:.2f}%"
        )

    else:

        epochs_without_improvement += 1


    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if epochs_without_improvement >= PATIENCE:

        print()
        print(
            "⏹ Early stopping triggered."
        )

        break


# ============================================================
# TRAINING COMPLETED
# ============================================================

training_time = (
    time.time() - start_time
)

print()
print("=" * 70)
print("✅ TRAINING COMPLETED")
print("=" * 70)

print(
    f"⏱ Training time: "
    f"{training_time / 60:.2f} minutes"
)

print(
    f"🏆 Best Validation Accuracy: "
    f"{best_val_accuracy:.2f}%"
)

print(
    f"💾 Model saved as: {MODEL_FILE}"
)


# ============================================================
# RESTORE BEST MODEL
# ============================================================

model.load_state_dict(
    best_model_weights
)

model.eval()


# ============================================================
# INDEPENDENT TEST EVALUATION
# ============================================================

print()
print("=" * 70)
print("🎯 FINAL INDEPENDENT TEST EVALUATION")
print("=" * 70)


all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels_batch in test_loader:

        images = images.to(device)

        outputs = model(images)

        _, predictions = torch.max(
            outputs,
            1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels_batch.numpy()
        )


all_predictions = np.array(
    all_predictions
)

all_labels = np.array(
    all_labels
)


# ============================================================
# TEST ACCURACY
# ============================================================

test_accuracy = (
    accuracy_score(
        all_labels,
        all_predictions
    ) * 100
)

print()
print(
    f"🎯 FINAL TEST ACCURACY: "
    f"{test_accuracy:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()
print("📊 CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

print()
print("🔲 CONFUSION MATRIX")
print("=" * 70)

print(cm)


# ============================================================
# PER-CLASS ACCURACY
# ============================================================

print()
print("📈 PER-CLASS ACCURACY")
print("=" * 70)

for i, class_name in enumerate(
    CLASS_NAMES
):

    class_total = cm[i].sum()

    class_correct = cm[i, i]

    class_accuracy = (
        100.0 *
        class_correct /
        class_total
    )

    print(
        f"{class_name}: "
        f"{class_accuracy:.2f}%"
    )


# ============================================================
# CONFUSION MATRIX PLOT
# ============================================================

plt.figure(
    figsize=(8, 6)
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

disp.plot(
    ax=plt.gca(),
    values_format="d"
)

plt.title(
    "ResNet18 3-Class Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    "resnet18_confusion_matrix.png",
    dpi=300
)

plt.close()


# ============================================================
# ACCURACY GRAPH
# ============================================================

epochs_completed = range(
    1,
    len(train_accuracies) + 1
)

plt.figure(
    figsize=(8, 6)
)

plt.plot(
    epochs_completed,
    train_accuracies,
    label="Training Accuracy"
)

plt.plot(
    epochs_completed,
    val_accuracies,
    label="Validation Accuracy"
)

plt.xlabel("Epoch")

plt.ylabel("Accuracy (%)")

plt.title(
    "ResNet18 Training and Validation Accuracy"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "resnet18_accuracy.png",
    dpi=300
)

plt.close()


# ============================================================
# LOSS GRAPH
# ============================================================

plt.figure(
    figsize=(8, 6)
)

plt.plot(
    epochs_completed,
    train_losses,
    label="Training Loss"
)

plt.plot(
    epochs_completed,
    val_losses,
    label="Validation Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title(
    "ResNet18 Training and Validation Loss"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "resnet18_loss.png",
    dpi=300
)

plt.close()


# ============================================================
# FINAL RESULTS
# ============================================================

print()
print("=" * 70)
print("🏁 FINAL RESULTS")
print("=" * 70)

print()
print(
    f"Best Validation Accuracy : "
    f"{best_val_accuracy:.2f}%"
)

print(
    f"Final Test Accuracy      : "
    f"{test_accuracy:.2f}%"
)

print()
print("Generated files:")

print(
    f"✅ {MODEL_FILE}"
)

print(
    "✅ resnet18_confusion_matrix.png"
)

print(
    "✅ resnet18_accuracy.png"
)

print(
    "✅ resnet18_loss.png"
)

print()
print("=" * 70)
print("🎉 TRAINING AND EVALUATION FINISHED!")
print("=" * 70)