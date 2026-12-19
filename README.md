# 3D 키포인트 기반 운동 동작 분류

MediaPipe로 추출한 3D 신체 키포인트(관절 33개)로 운동 동작 4가지를 분류하는 프로젝트입니다.

| 클래스 | 설명 |
|---|---|
| cross_knee_to_elbow | 한쪽 무릎을 들어 반대쪽 팔꿈치에 가까이 가져가는 동작 |
| jumping_jack | 점프하면서 양팔과 양다리를 벌렸다가 모으는 동작 |
| squat | 무릎과 엉덩이를 굽혔다가 일어나는 동작 |
| squat_to_press | 스쿼트 후 일어나면서 양팔을 머리 위로 뻗는 동작 |

## 결과 요약

최종 모델: **Baseline MLP** (입력 30프레임 × 99 → 128 → 64 → 4)

| 평가 | 정확도 |
|---|---|
| 검증 (시퀀스 280개) | 77.1% |
| 독립 테스트 (시퀀스 99개) | 78.8% |
| 독립 테스트 (영상 12개) | 75.0% (9 / 12) |

언더샘플링, 이동평균 후처리, Dropout, LSTM을 실험했으나 검증 정확도가 Baseline보다 높지 않아 채택하지 않았습니다. 자세한 내용은 보고서를 참고하세요.

## 환경

- Python 3.9.25
- 설치:

```
pip install -r requirements.txt
```

## 폴더 구조

```
final_project/
├── scripts/
│   ├── p1_create_raw_keypoints.py   # YouTube 영상 다운로드 + 키포인트 추출
│   ├── p1_2_post_processing.py      # 높이 보정, Unity용 CSV 생성
│   ├── p2_create_dataset.py         # 시퀀스 생성, 학습/검증 분할
│   ├── p3_train_mlp.py              # 학습 + 검증 혼동 행렬
│   └── p4_predict.py                # 테스트 평가 + Viser 시각화
├── utils/                           # Viser 시각화
├── data/
│   ├── raw_keypoints/<클래스>/      # 학습·검증 키포인트 (영상 32개)
│   ├── test_keypoints/<클래스>/     # 테스트 키포인트 (직접 촬영 영상 12개)
│   └── dataset/                     # p2가 만드는 학습·검증 데이터, labels.json
├── results/                         # 혼동 행렬, 예측 결과
├── checkpoints/
│   └── best_mlp.pth        # 최종 모델 (Baseline MLP)
└── requirements.txt
```

원본 영상(`data/raw_videos/`, `data/test_videos/`)은 저장소에 포함하지 않았습니다. 학습·검증 영상의 출처는 보고서의 출처 표에 있습니다. 키포인트가 이미 포함되어 있으므로 p1은 다시 실행하지 않아도 됩니다. (p1은 현재 직접 촬영한 테스트 영상의 키포인트 추출만 실행하며, YouTube 영상을 다시 받으려면 p1 맨 아래의 `main()` 주석을 해제합니다.)

## 재실행 순서

프로젝트 폴더(`final_project/`)에서 실행합니다.

```
python scripts/p1_2_post_processing.py
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
python scripts/p4_predict.py
```

- `p1_2`: 끝에 Viser 재생 창이 열립니다. 저장은 이미 끝난 상태이므로 `Ctrl+C`로 종료해도 됩니다.
- `p2`: 시드 42로 클래스마다 영상 6개는 학습, 2개는 검증으로 나눕니다.
- `p3`: 저장된 최종 모델(`checkpoints/best_mlp.pth`)로 검증 데이터를 평가하고, 혼동 행렬과 오분류 분석 결과를 `results/`에 저장합니다.
- `p4`: 테스트 영상 12개를 평가해 결과를 `results/`에 저장한 뒤 Viser를 엽니다. 터미널에 나오는 주소(`http://localhost:8080`)를 브라우저로 열면 영상을 골라 예측 결과를 볼 수 있습니다.

## 학습 명령

모델을 다시 학습하려면 `scripts/p3_train_mlp.py`의 `TRAIN_MODEL`을 `True`로 바꾼 뒤 실행합니다.

```
python scripts/p3_train_mlp.py
```

학습하면 `checkpoints/best_mlp.pth`가 새 모델로 덮어써집니다. 보고서와 같은 결과를 확인하려면 `TRAIN_MODEL = False`(기본값)인 상태로 실행하세요.

## 데모만 실행하기

학습 없이 저장된 모델로 바로 확인하려면:

```
python scripts/p4_predict.py
```

## 고정한 값

| 항목 | 값 |
|---|---|
| 분할 시드 / 학습 시드 | 42 / 42 |
| 시퀀스 길이 / 간격 | 30 / 15 프레임 |
| Epoch / Batch / Learning Rate | 30 / 16 / 0.001 |