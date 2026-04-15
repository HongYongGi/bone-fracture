# Bone Fracture Detection AI

X-ray 이미지 기반 골절(Fracture) 감지 AI 모델 프로젝트

## 프로젝트 개요

X-ray 영상에서 골절 여부를 이진 분류(fractured / not_fractured)하는 딥러닝 모델을 개발합니다.

## 데이터셋

Kaggle에서 수집한 골절 X-ray 이미지 데이터셋을 병합하여 사용합니다.

### 출처 및 다운로드

- [Bone Fracture Binary Classification](https://www.kaggle.com/datasets/ahmedashrafahmed/bone-fracture)
- [Fracture Multi-Region X-ray Data](https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data)

> 데이터셋 2는 데이터셋 1의 완전한 부분집합으로 확인되어, 데이터셋 1 기준으로 병합하였습니다.

```python
import kagglehub

# 데이터셋 다운로드
path = kagglehub.dataset_download("ahmedashrafahmed/bone-fracture")
print("Path to dataset files:", path)
```

### 데이터 구조

```
bone-fracture-data/
├── train/
│   ├── fractured/        (4,606장)
│   └── not_fractured/    (4,640장)
├── val/
│   ├── fractured/        (337장)
│   └── not_fractured/    (492장)
└── test/
    ├── fractured/        (238장)
    └── not_fractured/    (268장)
```

### 데이터 통계

| Split | fractured | not_fractured | 합계 |
|-------|-----------|---------------|------|
| Train | 4,606 | 4,640 | 9,246 |
| Val | 337 | 492 | 829 |
| Test | 238 | 268 | 506 |
| **Total** | **5,181** | **5,400** | **10,581** |

### 데이터 특성

- **포맷**: JPG, PNG, JPEG
- **해상도**: 대부분 224x224 (일부 원본 이미지는 다양한 해상도)
- **클래스 균형**: Train 기준 fractured:not_fractured = 49.8%:50.2% (균형 양호)
- **Augmentation**: 원본 이미지에 rotation, copy 기반 증강이 이미 적용됨
  - Train 기준 원본 약 657장, 증강 약 8,589장

### 주의사항

- 데이터에 이미 augmentation이 적용되어 있으므로, 모델 학습 시 추가 augmentation은 과적합에 유의
- 모델 입력 시 224x224로 리사이즈 권장

## 모델 성능

| 지표 | 값 |
|------|------|
| Test Accuracy | 99.01% |
| AUC | 0.9983 |
| Precision (fractured) | 99.57% |
| Recall (fractured) | 98.32% |
| F1-Score (fractured) | 98.94% |

## Grad-CAM 시각화

모델이 X-ray의 골절 부위에 집중하여 판단했음을 Grad-CAM 히트맵으로 확인할 수 있습니다.

![Grad-CAM Example](figures/gradcam_paper/gradcam_000.png)

## 라이선스

데이터셋: Open Data Commons Attribution License (ODC-By) v1.0
