# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos") #추가

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)
os.makedirs(RAW_TEST_DIR, exist_ok=True)  # 추가

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def download_youtube(url, video_dir=RAW_VIDEO_DIR):
    yt = YouTube(url)
    name = yt.video_id
    filepath = f"{video_dir}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=video_dir,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

# Test Data: 직접 촬영한 영상의 키포인트 추출
def extract_test_videos():

    class_names = [
        "cross_knee_to_elbow",
        "jumping_jack",
        "squat",
        "squat_to_press"
    ]

    for class_name in class_names:

        class_video_dir = os.path.join(
            TEST_VIDEO_DIR, class_name
        )

        class_keypoint_dir = os.path.join(
            RAW_TEST_DIR, class_name
        )

        os.makedirs(class_keypoint_dir, exist_ok=True)

        if not os.path.isdir(class_video_dir):
            print(f"Folder not found: {class_video_dir}")
            continue

        print(f"\nClass: {class_name}")

        for filename in sorted(os.listdir(class_video_dir)):

            if not filename.lower().endswith(".mp4"):
                continue

            video_path = os.path.join(
                class_video_dir, filename
            )

            name = os.path.splitext(filename)[0]

            print(f"Processing: {filename}")

            # 영상 간 추적 상태 초기화
            pose_model.reset()

            # 기존 키포인트 추출 함수 사용
            extract_3d_keypoints(
                video_path,
                class_keypoint_dir,
                name
            )

    print("\nTest keypoint extraction completed!")
# Test Data: 직접 촬영한 영상의 키포인트 추출


def main():
    class_url_dict = {
        "cross_knee_to_elbow": ["https://www.youtube.com/shorts/aQFLVDY0DMU", 
                                "https://www.youtube.com/shorts/kCOnoK2gzgQ", 
                                "https://www.youtube.com/shorts/l3nSpVbaUsg", 
                                "https://www.youtube.com/shorts/hCg9BwOO4PY", 
                                "https://www.youtube.com/shorts/Vr1-GXqcNQI", 
                                "https://www.youtube.com/shorts/v4CVrkRNhvs", 
                                "https://www.youtube.com/shorts/h8bHN2CuQVQ", 
                                "https://www.youtube.com/shorts/e2d14NQx7VM"],  # URL 8개
        "jumping_jack":        ["https://www.youtube.com/shorts/yg3KQQn3QWg", 
                                "https://www.youtube.com/shorts/bT2iY8IjEU0",
                                "https://www.youtube.com/shorts/vjKGK90UJHQ", 
                                "https://www.youtube.com/shorts/B2Bi9Xr6d2A", 
                                "https://www.youtube.com/shorts/nT-K3Npntpg", 
                                "https://www.youtube.com/shorts/9mJPxiC4wuI", 
                                "https://www.youtube.com/shorts/dGRoJ0vKIls", 
                                "https://www.youtube.com/shorts/qdodMSt24Y8"],  # URL 8개
        "squat":               ["https://www.youtube.com/shorts/4Ntle88WdKU", 
                                "https://www.youtube.com/shorts/3fl7uYmiMVw", 
                                "https://www.youtube.com/shorts/oG7FG_9nQds", 
                                "https://www.youtube.com/shorts/IOOQrRyypPw", 
                                "https://www.youtube.com/shorts/99ZSQOAoDO0", 
                                "https://www.youtube.com/shorts/4LyPqANVoDE", 
                                "https://www.youtube.com/shorts/fGHeUXlxUi4", 
                                "https://www.youtube.com/shorts/5pqz_CqIGSg"],  # URL 8개
        "squat_to_press":      ["https://www.youtube.com/shorts/bSPvrDNRaOg", 
                                "https://www.youtube.com/shorts/x0lCCVMSLCg", 
                                "https://www.youtube.com/shorts/5iYHZ61Fjo4", 
                                "https://www.youtube.com/shorts/ICDhyX9xwXs", 
                                "https://www.youtube.com/shorts/JNeWNavT5xM", 
                                "https://www.youtube.com/shorts/n2el_mFz8P0", 
                                "https://www.youtube.com/shorts/1G5wRd6LNJw", 
                                "https://www.youtube.com/shorts/eN-bnD9JqqU"],  # URL 8개
    }
    for class_name, url_list in class_url_dict.items():
        class_keypoint_dir = os.path.join(RAW_KEYPOINT_DIR, class_name)
        os.makedirs(class_keypoint_dir, exist_ok=True)
        class_video_dir = os.path.join(RAW_VIDEO_DIR, class_name)
        os.makedirs(class_video_dir, exist_ok=True)
        for url in url_list:
            if not url:
                continue
            video_path, name = download_youtube(url, class_video_dir)
            extract_3d_keypoints(video_path, class_keypoint_dir, name)
            # Optional : Diverse Types of Data

if __name__ == "__main__":
    # main()
    extract_test_videos()  # 테스트 영상 추출
