# vit-cifar10-pytorch

Vision Transformer(ViT)를 PyTorch 기본 레이어로 구현하고 CIFAR-10으로 학습했습니다. 학습된 모델의 패치 임베딩, 위치 임베딩, attention을 시각화해 ViT가 이미지를 어떻게 보는지 확인합니다.

## 결과

| 항목 | 값 |
|------|-----|
| 데이터 | CIFAR-10 (32×32, 10 클래스) |
| Test accuracy | **84.64%** |
| Test loss | 0.501 |

공식 test set 10,000장을 반으로 나눠 짝수 인덱스는 validation, 홀수 인덱스는 test로 씁니다. 위 수치는 test 쪽 5,000장의 결과입니다.

## 모델 구성

| 하이퍼파라미터 | 값 |
|----------------|-----|
| Patch size | 4 (패치 64개 + CLS 토큰) |
| Latent dim | 128 |
| Heads | 8 |
| Encoder layers | 12 |
| MLP hidden dim | 64 |
| Dropout | 0.1 |
| Optimizer | Adam, lr 2e-3 |
| Batch size | 128 |

학습 데이터 증강으로 RandomCrop(padding 2)과 RandomHorizontalFlip을 쓰고, WeightedRandomSampler로 클래스 균형을 맞춥니다.

## 구조

```
.
├── model.py              # LinearProjection, MultiheadedSelfAttention, TFencoderLayer, VisionTransformer
├── patchdata.py          # 이미지를 패치로 자르고 펼치는 PatchGenerator, CIFAR-10 DataLoader
├── test.py               # 정확도·손실 평가
├── vit.py                # 학습·평가 진입점
├── model.pth             # 학습된 가중치 (위 결과의 모델)
├── vit.ipynb             # Colab에서 학습·평가를 실행한 기록
└── visualization.ipynb   # 학습된 모델 시각화
```

## 실행

```bash
pip install torch torchvision matplotlib numpy opencv-python

# 학습 (validation 정확도가 오를 때마다 model.pth 저장)
python vit.py --drop_rate 0.1 --weight_decay 2e-4

# 저장된 가중치로 평가
python vit.py --pretrained 1 --mode test
```

CIFAR-10은 처음 실행할 때 `./data`에 내려받습니다. 노트북은 Google Colab에서 Drive를 마운트해 실행한 기록이라 첫 두 셀(경로 설정)은 환경에 맞게 바꿔야 합니다.

## 시각화

`visualization.ipynb`에서 학습된 모델을 세 가지 관점으로 봅니다.

1. **Linear Projection Weights**: 패치를 latent 벡터로 보내는 가중치를 4×4 RGB 필터로 되돌려 봅니다.
2. **Positional Embedding**: 패치 위치마다 다른 위치와의 코사인 유사도를 8×8 격자로 그립니다.
3. **Attention**: 12개 레이어 × 8개 head의 attention map과, 원본 이미지 위의 attention을 봅니다.

## 출처

[인프런 「딥러닝 비전트랜스포머」](https://www.inflearn.com/course/%EB%94%A5%EB%9F%AC%EB%8B%9D-%EB%B9%84%EC%A0%84%ED%8A%B8%EB%9E%9C%EC%8A%A4%ED%8F%AC%EB%A8%B8) 강의의 실습 코드를 바탕으로 정리했습니다.

- Dosovitskiy et al., [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929), ICLR 2021
