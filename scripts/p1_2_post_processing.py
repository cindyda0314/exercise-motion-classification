import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#실험2 
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import uniform_filter1d
import time

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")
# 추가: 분석 결과 저장 경로
RESULT_DIR = Path(ROOT) / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    #추가
    analysis_results = []
    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        # Raw keypoint 분석 추가 코드
        if len(raw_seq) >= 3:
            smooth = uniform_filter1d(raw_seq, size=5, axis=0, mode="nearest")
            score = np.linalg.norm(raw_seq - smooth, axis=2)

        
            analysis_results.append({
                "class": Path(path).parent.name,
                "video": Path(path).stem,
                "frames": len(raw_seq),
                "mean_score": score.mean(),
                "wrist_score": score[:, [15, 16]].mean(),
                "elbow_score": score[:, [13, 14]].mean(),
                "knee_score": score[:, [25, 26]].mean(),
                "ankle_score": score[:, [27, 28]].mean()
            })
        # Raw keypoint 분석 추가 코드
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)
    
    # 분석 결과 저징 코드 추가
    df = pd.DataFrame(analysis_results)

    df.to_csv(
        RESULT_DIR / "keypoint_analysis.csv",
        index=False
    )

    print("\nVideo-wise analysis:")
    print(df.to_string(index=False))

    summary = df.groupby("class")[
        ["mean_score", "wrist_score",
         "elbow_score", "knee_score", "ankle_score"]
    ].mean()

    print("\nClass-wise analysis:")
    print(summary)

    summary.to_csv(
        RESULT_DIR / "keypoint_class_summary.csv"
    )

    # Save graph
    summary.plot(kind="bar", figsize=(11, 6))

    plt.title("Raw Keypoint Motion Variation")
    plt.ylabel("Mean deviation from moving average (m)")
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "keypoint_analysis.png",
        dpi=300
    )

    plt.close()

    print("\nTop 5 wrist variation videos:")
    print(
        df.nlargest(5, "wrist_score").to_string(index=False)
    )

    print("\nKeypoint analysis completed!")
    # 분석 결과 저징 코드 추가
    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    #vis = PoseViser(fps=60)
    #raw = np.load(f"./data/processed/{base}_target.npy")
    #print(raw.shape)
    #vis.play_sequence(raw)

    # Viser: 클래스 및 영상 선택
    vis = PoseViser(fps=30)

    class_videos = {}

    for path in sorted(paths):
        class_name = Path(path).parent.name
        class_videos.setdefault(class_name, []).append(path)

    classes = sorted(class_videos.keys())

    class_dropdown = vis.server.gui.add_dropdown(
        "Class",
        options=classes,
        initial_value=classes[0]
    )

    video_dropdown = vis.server.gui.add_dropdown(
        "Video",
        options=[
            Path(p).stem for p in class_videos[classes[0]]
        ]
    )

    @class_dropdown.on_update
    def _(_event):
        video_dropdown.options = [
            Path(p).stem
            for p in class_videos[class_dropdown.value]
        ]
        video_dropdown.value = video_dropdown.options[0]

    current_selection = None
    seq = None
    frame = 0

    try:
        while True:
            selection = (
                class_dropdown.value,
                video_dropdown.value
            )

            if selection != current_selection:
                matches = [
                    p for p in class_videos[selection[0]]
                    if Path(p).stem == selection[1]
                ]

                if not matches:
                    time.sleep(0.05)
                    continue

                seq = load_raw_keypoints(matches[0])
                current_selection = selection
                frame = 0

            vis._update_frame(seq[frame])
            frame = (frame + 1) % len(seq)

            time.sleep(1 / vis.fps)

    except KeyboardInterrupt:
        print("Stopped.")

if __name__ == "__main__":
    main()
