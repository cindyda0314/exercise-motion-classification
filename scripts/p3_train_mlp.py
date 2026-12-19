
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 혼동행렬
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 혼동행렬 및 실패 분석
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# False: 기존 Baseline 모델로 실패 분석
# True: 모델 재학습
TRAIN_MODEL = False

CHECKPOINT_PATH = MODEL_DIR / (
    "best_mlp.pth" if TRAIN_MODEL else "best_mlp.pth"
)


# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=4):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            # nn.Dropout(p=0.1),  # Experiment 3
            nn.Linear(128, 64),
            nn.ReLU(),
            # nn.Dropout(p=0.1),  # Experiment 3
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# Experiment 4: LSTM
# class ActionLSTM(nn.Module):
#     def __init__(self, input_size=99, hidden_size=128, num_classes=4):
#         super().__init__()
#
#         self.lstm = nn.LSTM(
#             input_size=input_size,
#             hidden_size=hidden_size,
#             num_layers=1,
#             batch_first=True
#         )
#
#         self.fc = nn.Linear(hidden_size, num_classes)
#
#     def forward(self, x):
#         out, _ = self.lstm(x)
#         out = out[:, -1, :]
#         return self.fc(out)


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Create MLP model
    model = ActionMLP(num_classes=4).to(device)

    # Create LSTM model
    # model = ActionLSTM(num_classes=4).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    # ===================================
    # Training
    # TRAIN_MODEL=False이면 학습하지 않음
    # ===================================

    if TRAIN_MODEL:

        for epoch in range(EPOCHS):

            # Training
            model.train()
            train_loss = 0.0
            train_correct = 0

            for X, y in train_loader:
                X, y = X.to(device), y.to(device)

                optimizer.zero_grad()

                logits = model(X)
                loss = criterion(logits, y)

                loss.backward()
                optimizer.step()

                train_loss += loss.item() * len(y)
                train_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

            # Validation
            model.eval()
            val_loss = 0.0
            val_correct = 0

            with torch.no_grad():
                for X, y in val_loader:
                    X, y = X.to(device), y.to(device)

                    logits = model(X)
                    loss = criterion(logits, y)

                    val_loss += loss.item() * len(y)
                    val_correct += (
                        logits.argmax(dim=1) == y
                    ).sum().item()

            train_loss /= len(train_dataset)
            val_loss /= len(val_dataset)

            train_acc = train_correct / len(train_dataset)
            val_acc = val_correct / len(val_dataset)

            print(
                f"Epoch {epoch + 1:02d}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.3f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.3f}"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc

                torch.save(
                    model.state_dict(),
                    CHECKPOINT_PATH
                )

        print("\nTraining completed.")
        print(f"Best validation accuracy: {best_val_acc:.3f}")

    else:
        print("\nTraining skipped.")
        print("Loading existing Baseline model.")

    # ===================================
    # Load the best validation model
    # ===================================

    model.load_state_dict(
        torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    print("Loaded checkpoint:", CHECKPOINT_PATH.name)

    y_true = []
    y_pred = []

    # Failure Analysis: 확신도 저장
    confidences = []
    all_probs = []

    # Predict validation data
    with torch.no_grad():
        for X, y in val_loader:
            X = X.to(device)
            logits = model(X)

            # 클래스별 확률 및 확신도
            probs = torch.softmax(logits, dim=1)
            confidence, preds = probs.max(dim=1)

            y_true.extend(y.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

            confidences.extend(confidence.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # Load class labels
    with open(
        DATA_DIR / "labels.json",
        "r",
        encoding="utf-8"
    ) as f:
        labels = json.load(f)

    class_names = sorted(labels, key=labels.get)

    # ===================================
    # Failure Analysis
    # ===================================

    metadata = pd.read_csv(
        DATA_DIR / "val_metadata.csv"
    )
    # sequence_index가 없으면 자동 생성
    if "sequence_index" not in metadata.columns:
        metadata.insert(0, "sequence_index", np.arange(len(metadata)))

    # 검증 데이터와 메타데이터 일치 확인
    assert len(metadata) == len(y_true) == len(y_pred)

    assert metadata["class"].map(labels).tolist() == list(y_true)

    # 실제 클래스
    metadata["actual"] = [
        class_names[i] for i in y_true
    ]

    # 예측 클래스
    metadata["predicted"] = [
        class_names[i] for i in y_pred
    ]

    # 예측 확신도 (%)
    metadata["confidence"] = np.round(
        np.array(confidences) * 100, 2
    )

    # 정분류 및 오분류 여부
    metadata["correct"] = (
        np.array(y_true) == np.array(y_pred)
    )

    # 클래스별 예측 확률
    all_probs = np.asarray(all_probs)

    for i, name in enumerate(class_names):
        metadata[f"prob_{name}"] = np.round(
            all_probs[:, i] * 100, 2
        )

    # 전체 검증 결과 저장
    metadata.to_csv(
        RESULT_DIR / "validation_predictions.csv",
        index=False
    )

    # 전체 오분류 추출
    failures = metadata[
        metadata["correct"] == False
    ].copy()

    failures.to_csv(
        RESULT_DIR / "failure_analysis.csv",
        index=False
    )

    # Squat와 Squat to Press 사이의 오분류 추출
    squat_failures = failures[
        (
            (failures["actual"] == "squat") &
            (failures["predicted"] == "squat_to_press")
        ) |
        (
            (failures["actual"] == "squat_to_press") &
            (failures["predicted"] == "squat")
        )
    ].copy()

    squat_failures.to_csv(
        RESULT_DIR / "squat_failure_analysis.csv",
        index=False
    )

    # 오분류 결과 출력
    display_columns = [
        "sequence_index",
        "video",
        "start_frame",
        "end_frame",
        "actual",
        "predicted",
        "confidence"
    ]

    print("\nMisclassified sequences:")
    print(
        failures[display_columns].to_string(index=False)
    )

    print("\nSquat vs Squat to Press failures:")
    print(
        squat_failures[display_columns].to_string(index=False)
    )

    print("\nTotal validation sequences:", len(metadata))
    print("Total failures:", len(failures))
    print("Squat pair failures:", len(squat_failures))

    # ===================================
    # Confusion Matrix
    # ===================================

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    ConfusionMatrixDisplay(
        cm,
        display_labels=class_names
    ).plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        values_format="d"
    )

    # ax.set_title("Baseline MLP - Validation Confusion Matrix")
    # ax.set_title("Experiment 1 - Undersampling")
    # ax.set_title("Experiment 2 - Moving Average")
    # ax.set_title("Experiment 3 - Dropout")
    # ax.set_title("Experiment 4 - LSTM")

    ax.set_title("Final Baseline - Failure Analysis")

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "confusion_matrix_failure_analysis.png",
        # RESULT_DIR / "confusion_matrix_exp4.png",
        # RESULT_DIR / "confusion_matrix_exp3.png",
        # RESULT_DIR / "confusion_matrix_exp2.png",
        # RESULT_DIR / "confusion_matrix_exp1.png",
        # RESULT_DIR / "confusion_matrix_baseline.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Print results
    print("\nConfusion Matrix:")
    print(cm)

    print("\nClass-wise Accuracy:")

    for i, name in enumerate(class_names):
        total = cm[i].sum()
        acc = cm[i, i] / total if total > 0 else 0
        print(f"{name}: {acc * 100:.2f}%")

    print(
        f"\nValidation Accuracy: "
        f"{np.mean(np.array(y_true) == np.array(y_pred)) * 100:.2f}%"
    )

    print("Confusion matrix saved successfully!")

    print("\nFailure analysis completed!")
    print("Saved: validation_predictions.csv")
    print("Saved: failure_analysis.csv")
    print("Saved: squat_failure_analysis.csv")
    print("Saved: confusion_matrix_failure_analysis.png")


if __name__ == "__main__":
    main()
