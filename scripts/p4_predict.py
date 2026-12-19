
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
import os
import time

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from utils.viser_test import PoseViser
from importlib import import_module

# Import the same model used during training
ActionMLP = import_module("p3_train_mlp").ActionMLP

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

TEST_DIR = ROOT / "data" / "test_keypoints"
VAL_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"

RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_PATH = TEST_DIR / "squat" / "s1.npz"

# 시각화 실행 여부
SHOW_VISER = True

# 전체 테스트 평가 실행 여부
RUN_TEST_EVALUATION = True

SEQ_LENGTH = 30
STRIDE = 15


def load_raw_keypoints(path):

    if path.suffix == ".npy":

        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(
            f"Invalid processed data shape: {motion.shape}"
        )

    elif path.suffix == ".npz":

        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=[
                "frame", "landmark",
                "x", "y", "z", "visibility"
            ]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):

            group = group.sort_values("landmark")

            pts = group[["x", "y", "z"]].values

            pts_seq.append(pts)

        return np.array(pts_seq)

    raise ValueError(f"Unsupported file: {path}")


def create_sequences(motion):

    """Convert (T, 33, 3) to (N, 30, 99)."""

    if motion.ndim != 3 or motion.shape[1:] != (33, 3):

        raise ValueError(
            f"Invalid motion shape: {motion.shape}"
        )

    if not np.isfinite(motion).all():

        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(
        0,
        len(motion) - SEQ_LENGTH + 1,
        STRIDE
    ):

        clip = motion[start:start + SEQ_LENGTH]

        sequences.append(
            clip.reshape(SEQ_LENGTH, 99)
        )

    if not sequences:

        raise ValueError(
            "Video is shorter than 30 detected frames."
        )

    return np.asarray(
        sequences,
        dtype=np.float32
    )


def export_unity_csv(motion, output_path):

    """
    motion: (T, 33, 3)
    output: Unity-compatible CSV
    """

    rows = []

    T, n_bones, _ = motion.shape

    for t in range(T):

        for b in range(n_bones):

            x, y, z = motion[t, b]

            rows.append([
                t, b, x, y, z, 1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")


# ===================================
# Independent Test Evaluation
# ===================================

def evaluate_test_videos(model, device, labels):

    id_to_label = {
        v: k for k, v in labels.items()
    }

    class_names = sorted(
        labels,
        key=labels.get
    )

    video_results = []
    sequence_results = []
    skipped_videos = []

    video_y_true = []
    video_y_pred = []

    sequence_y_true = []
    sequence_y_pred = []

    for class_name in class_names:

        class_dir = TEST_DIR / class_name

        paths = sorted(
            class_dir.glob("*.npz")
        )

        print(f"\nClass: {class_name}")

        for path in paths:

            try:

                motion = load_raw_keypoints(path)

                sequences = create_sequences(motion)

            except Exception as e:

                print(f"Skipped: {path.name} / {e}")

                skipped_videos.append({
                    "video": path.name,
                    "actual": class_name,
                    "reason": str(e)
                })

                continue

            X = torch.from_numpy(
                sequences
            ).to(device)

            with torch.no_grad():

                logits = model(X)

                probabilities = torch.softmax(
                    logits,
                    dim=1
                )

            # -----------------------------
            # Video-level prediction
            # -----------------------------

            avg_probabilities = probabilities.mean(
                dim=0
            )

            predicted_id = (
                avg_probabilities.argmax().item()
            )

            predicted_label = id_to_label[
                predicted_id
            ]

            confidence = (
                avg_probabilities[
                    predicted_id
                ].item() * 100
            )

            actual_id = labels[class_name]

            correct = predicted_id == actual_id

            video_y_true.append(actual_id)
            video_y_pred.append(predicted_id)

            video_results.append({
                "video": path.name,
                "actual": class_name,
                "predicted": predicted_label,
                "frames": len(motion),
                "sequences": len(sequences),
                "confidence": round(confidence, 2),
                "correct": correct
            })

            print(
                f"{path.name} | "
                f"Actual: {class_name} | "
                f"Predicted: {predicted_label} | "
                f"Confidence: {confidence:.2f}% | "
                f"{'Correct' if correct else 'Incorrect'}"
            )

            # -----------------------------
            # Sequence-level prediction
            # -----------------------------

            seq_confidences, seq_preds = (
                probabilities.max(dim=1)
            )

            with np.load(
                path,
                allow_pickle=True
            ) as npz:

                frame_numbers = np.unique(
                    npz["data"][:, 0]
                ).astype(int)

            for i in range(len(sequences)):

                seq_pred_id = seq_preds[i].item()

                seq_pred_label = id_to_label[
                    seq_pred_id
                ]

                start = i * STRIDE
                end = start + SEQ_LENGTH - 1

                sequence_y_true.append(actual_id)
                sequence_y_pred.append(seq_pred_id)

                sequence_results.append({
                    "video": path.name,
                    "actual": class_name,
                    "predicted": seq_pred_label,
                    "start_index": start,
                    "end_index": end,
                    "start_frame": int(
                        frame_numbers[start]
                    ),
                    "end_frame": int(
                        frame_numbers[end]
                    ),
                    "confidence": round(
                        seq_confidences[i].item() * 100,
                        2
                    ),
                    "correct": seq_pred_id == actual_id
                })

    # -----------------------------
    # Save test results
    # -----------------------------

    if skipped_videos:

        pd.DataFrame(skipped_videos).to_csv(
            RESULT_DIR / "test_skipped_videos.csv",
            index=False
        )

    if not video_results:

        raise RuntimeError(
            "No valid test videos found."
        )

    video_df = pd.DataFrame(video_results)

    sequence_df = pd.DataFrame(sequence_results)

    video_df.to_csv(
        RESULT_DIR / "test_video_predictions.csv",
        index=False
    )

    sequence_df.to_csv(
        RESULT_DIR / "test_sequence_predictions.csv",
        index=False
    )

    video_failures = video_df[
        video_df["correct"] == False
    ]

    sequence_failures = sequence_df[
        sequence_df["correct"] == False
    ]

    video_failures.to_csv(
        RESULT_DIR / "test_video_failures.csv",
        index=False
    )

    sequence_failures.to_csv(
        RESULT_DIR / "test_sequence_failures.csv",
        index=False
    )

    # -----------------------------
    # Accuracy
    # -----------------------------

    video_accuracy = np.mean(
        np.array(video_y_true)
        == np.array(video_y_pred)
    ) * 100

    sequence_accuracy = np.mean(
        np.array(sequence_y_true)
        == np.array(sequence_y_pred)
    ) * 100

    print("\n========== Test Results ==========")

    print("Evaluated videos:", len(video_df))
    print("Skipped videos:", len(skipped_videos))

    print(
        "Correct videos:",
        int(video_df["correct"].sum())
    )

    print(
        "Incorrect videos:",
        len(video_failures)
    )

    print(
        f"Video-level accuracy: "
        f"{video_accuracy:.2f}%"
    )

    print(
        "\nTotal sequences:",
        len(sequence_df)
    )

    print(
        "Correct sequences:",
        int(sequence_df["correct"].sum())
    )

    print(
        "Incorrect sequences:",
        len(sequence_failures)
    )

    print(
        f"Sequence-level accuracy: "
        f"{sequence_accuracy:.2f}%"
    )

    # -----------------------------
    # Confusion matrices
    # -----------------------------

    for title, true, pred, filename in [

        (
            "Independent Test - Video Level",
            video_y_true,
            video_y_pred,
            "confusion_matrix_test_video.png"
        ),

        (
            "Independent Test - Sequence Level",
            sequence_y_true,
            sequence_y_pred,
            "confusion_matrix_test_sequence.png"
        )

    ]:

        cm = confusion_matrix(
            true,
            pred,
            labels=list(range(len(class_names)))
        )

        fig, ax = plt.subplots(
            figsize=(9, 7)
        )

        ConfusionMatrixDisplay(
            cm,
            display_labels=class_names
        ).plot(
            ax=ax,
            cmap="Blues",
            xticks_rotation=45,
            values_format="d"
        )

        ax.set_title(title)

        plt.tight_layout()

        plt.savefig(
            RESULT_DIR / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"\n{title}")
        print(cm)

        print("\nClass-wise Accuracy:")

        for i, name in enumerate(class_names):

            total = cm[i].sum()

            if total > 0:

                acc = cm[i, i] / total * 100

                print(f"{name}: {acc:.2f}%")

            else:

                print(f"{name}: N/A")

    print("\nTest evaluation completed!")


# ===================================
# Interactive Visualization
# ===================================

def visualize_predictions(model, device, labels):

    id_to_label = {
        v: k for k, v in labels.items()
    }

    class_names = sorted(
        labels,
        key=labels.get
    )

    # 검증 및 테스트 영상 목록
    val_metadata = pd.read_csv(
        ROOT / "data" / "dataset" / "val_metadata.csv"
    )

    video_paths = {
        "Validation": {},
        "Test": {}
    }

    for class_name in class_names:

        val_ids = val_metadata.loc[
            val_metadata["class"] == class_name,
            "video"
        ].unique()

        video_paths["Validation"][class_name] = [

            p for p in sorted(
                (VAL_KEYPOINT_DIR / class_name).glob(
                    "*.npz"
                )
            )

            if p.stem in val_ids

        ]

        video_paths["Test"][class_name] = sorted(
            (TEST_DIR / class_name).glob("*.npz")
        )

    # Viser 실행
    vis = PoseViser(fps=30)

    # ===================================
    # 스켈레톤 위 예측 라벨 추가
    # ===================================

    prediction_label = vis.server.scene.add_label(
        "/prediction_label",
        text="Loading...",
        position=(0.0, 2.0, 0.0)
    )

    # -----------------------------------
    # 영상 선택 UI
    # -----------------------------------

    dataset_dropdown = vis.server.gui.add_dropdown(
        "Dataset",
        options=["Test", "Validation"],
        initial_value="Test"
    )

    class_dropdown = vis.server.gui.add_dropdown(
        "Actual Class",
        options=class_names,
        initial_value=class_names[0]
    )

    initial_paths = video_paths[
        "Test"
    ][class_names[0]]

    video_dropdown = vis.server.gui.add_dropdown(
        "Video",
        options=[p.name for p in initial_paths],
        initial_value=initial_paths[0].name
    )

    # -----------------------------------
    # 영상 전체 예측 결과
    # -----------------------------------

    actual_text = vis.server.gui.add_text(
        "Ground Truth",
        initial_value="",
        disabled=True
    )

    video_pred_text = vis.server.gui.add_text(
        "Video Prediction",
        initial_value="",
        disabled=True
    )

    video_conf_text = vis.server.gui.add_text(
        "Video Confidence",
        initial_value="",
        disabled=True
    )

    video_result_text = vis.server.gui.add_text(
        "Video Result",
        initial_value="",
        disabled=True
    )

    # -----------------------------------
    # 현재 시퀀스 예측 결과
    # -----------------------------------

    frame_text = vis.server.gui.add_text(
        "Current Frame",
        initial_value="",
        disabled=True
    )

    sequence_text = vis.server.gui.add_text(
        "Sequence Range",
        initial_value="",
        disabled=True
    )

    seq_pred_text = vis.server.gui.add_text(
        "Sequence Prediction",
        initial_value="",
        disabled=True
    )

    seq_conf_text = vis.server.gui.add_text(
        "Sequence Confidence",
        initial_value="",
        disabled=True
    )

    seq_result_text = vis.server.gui.add_text(
        "Sequence Result",
        initial_value="",
        disabled=True
    )

    # -----------------------------------
    # 재생 설정
    # -----------------------------------

    playback_dropdown = vis.server.gui.add_dropdown(
        "Playback Mode",
        options=["Full Video", "Failure Only"],
        initial_value="Full Video"
    )

    speed_slider = vis.server.gui.add_slider(
        "Playback Speed",
        min=0.25,
        max=2.0,
        step=0.25,
        initial_value=1.0
    )

    play_checkbox = vis.server.gui.add_checkbox(
        "Play",
        initial_value=True
    )

    # 데이터 또는 클래스 변경 시
    # 영상 목록 갱신

    def update_video_options():

        paths = video_paths[
            dataset_dropdown.value
        ][class_dropdown.value]

        options = [p.name for p in paths]

        if options:

            video_dropdown.options = options

            video_dropdown.value = options[0]

    @dataset_dropdown.on_update
    def _(_event):

        update_video_options()

    @class_dropdown.on_update
    def _(_event):

        update_video_options()

    # -----------------------------------
    # 영상 로딩 및 모델 예측
    # -----------------------------------

    previous_selection = None
    previous_mode = None

    motion = None
    display_motion = None

    frame_idx = 0
    failure_idx = 0

    print("\nViser visualization started.")

    print(
        "Open the Viser URL shown in the terminal."
    )

    while True:

        selection = (
            dataset_dropdown.value,
            class_dropdown.value,
            video_dropdown.value
        )

        # 다른 영상을 선택했을 때

        if selection != previous_selection:

            dataset_name, actual_label, video_name = (
                selection
            )

            paths = video_paths[
                dataset_name
            ][actual_label]

            path = next(
                (
                    p for p in paths
                    if p.name == video_name
                ),
                None
            )

            if path is None:

                time.sleep(0.1)

                continue

            motion = load_raw_keypoints(path)

            sequences = create_sequences(motion)

            with np.load(
                path,
                allow_pickle=True
            ) as npz:

                frame_numbers = np.unique(
                    npz["data"][:, 0]
                ).astype(int)

            X = torch.from_numpy(
                sequences
            ).to(device)

            with torch.no_grad():

                logits = model(X)

                probabilities = torch.softmax(
                    logits,
                    dim=1
                )

            # 영상 전체 예측

            avg_probs = probabilities.mean(dim=0)

            video_pred_id = avg_probs.argmax().item()

            video_pred = id_to_label[
                video_pred_id
            ]

            video_conf = (
                avg_probs[video_pred_id].item() * 100
            )

            # 시퀀스별 예측

            seq_confs, seq_preds = probabilities.max(
                dim=1
            )

            seq_confs = seq_confs.cpu().numpy()

            seq_preds = seq_preds.cpu().numpy()

            actual_id = labels[actual_label]

            # 오분류 시퀀스 번호

            failure_indices = np.where(
                seq_preds != actual_id
            )[0]

            # 영상 전체 결과 표시

            actual_text.value = actual_label

            video_pred_text.value = video_pred

            video_conf_text.value = (
                f"{video_conf:.2f}%"
            )

            video_result_text.value = (
                "CORRECT"
                if video_pred == actual_label
                else "INCORRECT"
            )

            # 시각화용 높이 보정
            # 모델 입력 좌표에는 적용하지 않음

            display_motion = motion.copy()

            floor_y = np.minimum(
                display_motion[:, 31, 1],
                display_motion[:, 32, 1]
            )

            display_motion[:, :, 1] -= (
                floor_y[:, None]
            )

            frame_idx = 0
            failure_idx = 0

            previous_selection = selection

            previous_mode = None

            print(f"\nSelected: {path.name}")
            print(f"Actual: {actual_label}")
            print(f"Predicted: {video_pred}")
            print(f"Confidence: {video_conf:.2f}%")

            print(
                f"Failed sequences: "
                f"{len(failure_indices)}"
            )

        if motion is None:

            time.sleep(0.1)

            continue

        # -----------------------------------
        # 재생 범위 결정
        # -----------------------------------

        current_mode = playback_dropdown.value

        if current_mode != previous_mode:

            frame_idx = 0

            failure_idx = 0

            previous_mode = current_mode

        if (
            current_mode == "Failure Only"
            and len(failure_indices) > 0
        ):

            seq_idx = int(
                failure_indices[failure_idx]
            )

            start = seq_idx * STRIDE

            end = start + SEQ_LENGTH - 1

            current_frame = start + frame_idx

        else:

            current_frame = frame_idx

            seq_idx = min(
                current_frame // STRIDE,
                len(seq_preds) - 1
            )

            start = seq_idx * STRIDE

            end = start + SEQ_LENGTH - 1

            if current_frame > end:

                seq_idx = None

        # -----------------------------------
        # 현재 프레임 시각화
        # -----------------------------------

        vis._update_frame(
            display_motion[current_frame]
        )

        frame_text.value = (
            f"{frame_numbers[current_frame]}"
        )

        if seq_idx is not None:

            seq_pred = id_to_label[
                int(seq_preds[seq_idx])
            ]

            seq_conf = float(
                seq_confs[seq_idx] * 100
            )

            sequence_text.value = (
                f"{frame_numbers[start]} ~ "
                f"{frame_numbers[end]}"
            )

            seq_pred_text.value = seq_pred

            seq_conf_text.value = (
                f"{seq_conf:.2f}%"
            )

            seq_result_text.value = (
                "CORRECT"
                if seq_pred == actual_label
                else "INCORRECT"
            )

            # ===================================
            # 스켈레톤 위 예측 라벨 업데이트
            # ===================================

            status = (
                "CORRECT"
                if seq_pred == actual_label
                else "INCORRECT"
            )

            prediction_label.text = (
                f"Actual: "
                f"{actual_label.replace('_', ' ').title()}\n"
                f"Prediction: "
                f"{seq_pred.replace('_', ' ').title()}\n"
                f"Confidence: {seq_conf:.2f}% | {status}"
            )

        else:

            sequence_text.value = "Not evaluated"

            seq_pred_text.value = "-"

            seq_conf_text.value = "-"

            seq_result_text.value = "-"

            prediction_label.text = "Not evaluated"

        # -----------------------------------
        # 다음 프레임
        # -----------------------------------

        if play_checkbox.value:

            frame_idx += 1

            if (
                current_mode == "Failure Only"
                and len(failure_indices) > 0
            ):

                if frame_idx >= SEQ_LENGTH:

                    frame_idx = 0

                    failure_idx = (
                        failure_idx + 1
                    ) % len(failure_indices)

            else:

                if frame_idx >= len(motion):

                    frame_idx = 0

        time.sleep(
            1.0 / (30 * speed_slider.value)
        )


# ===================================
# Main
# ===================================

def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # Load class labels

    with open(
        LABEL_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        labels = json.load(f)

    # Load trained model

    model = ActionMLP(
        num_classes=len(labels)
    ).to(device)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    # 전체 테스트 평가

    if RUN_TEST_EVALUATION:

        evaluate_test_videos(
            model,
            device,
            labels
        )

    # 시각화 실행

    if SHOW_VISER:

        visualize_predictions(
            model,
            device,
            labels
        )


if __name__ == "__main__":

    main()
