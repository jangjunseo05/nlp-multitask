# GPT-2 기반 멀티태스크 NLP — 감성 분류 · 패러프레이즈 탐지

[English](README.en.md)

## 📌 프로젝트 개요
NLP 수업 과제로, 주어진 GPT-2 코드 틀의 빈 핵심 연산(셀프 어텐션 · 트랜스포머 레이어 · AdamW 등)을 채워 완성하고, 과제마다 다른 기법을 적용해 파인튜닝했습니다.

## 🛠️ 과제별 적용 기법

### 1️⃣ 감성 분류 (SST-5)
- 학습 데이터에서 수가 적은 세 클래스(매우 부정 · 중립 · 매우 긍정)의 문장을 복제해 클래스별 수를 평균 수준으로 맞췄습니다(오버샘플링, 8,544 → 9,664개).
- 2단계 Joint-Cascade 분류기도 시험했지만 단일 모델보다 낮아(매크로 F1 0.424 vs 0.440) 단일 모델을 택했습니다.

### 2️⃣ 패러프레이즈 탐지 (Quora)
- LoRA(r=8)로 전체 파라미터의 0.65%만 학습했습니다.
- 확신하면서 틀린 예(확신도 0.7 초과)에 확신이 낮은 정답 일부를 섞어 1 epoch 더 학습하는 Hard Negative 재학습도 시험했지만, 베이스라인보다 낮았습니다.

## 📊 결과 (dev)
* **감성 분류:** SST-5 매크로 F1 0.411 → 0.440 (오버샘플링), 정확도 0.461 → 0.451
* **패러프레이즈:** LoRA 정확도 0.829
* 저장소의 `predictions/classification/base/full-model-sst-dev-out.csv`는 위 수치와 다른 실행의 결과입니다(매크로 F1 0.4495).
* 패러프레이즈 탐지는 Hugging Face `GPT2Model`에 PEFT LoRA를 적용했고, 코드 틀을 채워 완성한 GPT-2는 감성 분류에 사용했습니다.

> 저장소에는 소넷 생성 과제 코드도 포함되어 있습니다.

### 제출한 최종 보고서 · 발표 자료와 다른 점
이 README와 포트폴리오는 저장소의 코드와 데이터를 다시 확인해 썼기 때문에, 제출한 보고서 · 발표 자료와 다른 부분이 있습니다.
- **감성 분류:** 보고서에는 "리프레이징 증강"으로 적었지만, 실제 학습 데이터에 추가된 문장은 원문을 그대로 복제한 것이라 오버샘플링으로 고쳐 적었습니다. 2단계 Cascade는 단일 모델보다 낮아 단일 모델 결과를 기준으로 했습니다.
- **소넷 생성:** 학습 데이터 형식 때문에 각운 손실이 실제 학습에 반영되지 않은 것을 확인해, 보고서의 소넷 결과는 싣지 않았습니다.

## 실행 가이드
이 저장소의 `main.ipynb`를 Colab 또는 로컬 Jupyter 환경에서 실행하여 프로젝트를 확인할 수 있습니다.<br>
main.ipynb 파일에 들어가서 위부터 Shift + Enter만 입력하면 Part-1부터 Part-2까지 모델의 학습, 모델 가중치 저장, test output csv 저장을 진행하도록 jupyter notebook을 작성했습니다.

Part-2에서 사용되는 pronouncing, bert_score를 install하고 시작합니다. (Part-1에서는 활용하지 않습니다.)
해당 주피터 노트북을 모두 실행시키면 각 폴더에 각 모델의 .pt파일(모델 가중치)과 test 데이터에 대한 예측 파일이 각 폴더 내의 predictions 폴더에 .csv 파일 형태로 저장됩니다.

## Part-1
nlp2025-1_part1 폴더에서 코드 채우기 과제를 수행했습니다.

## Part-2
nlp2025-1_part2 폴더에서 모델의 성능을 높이는 과제를 수행했습니다.
만들어지는 결과물은 다음과 같이 총 7개의 모델(classifier 모델 4개, sonnet 모델 1개, paraphrase 모델 2개)과 4개의 test output이 있습니다.
- Classifier
  - base 모델은 cascade 기법을 적용하지 않은 단일 모델입니다.
  - nlp2025-1_part2/sst-classifier_base.pt
  - nlp2025-1_part2/cfimdb-classifier_base.pt
  - nlp2025-1_part2/sst-classifier_cascade.pt
  - nlp2025-1_part2/cfimdb-classifier_cascade.pt
- Sonnet
  - nlp2025-1_part2/best_sonnet_generation.pt
- Paraphrase
  - Paraphrase 모델은 hard negative priority의 적용 여부에 따라 모델이 저장됩니다. 5epoch를 통해 best 모델을 저장 후 해당 모델을 load하여 hard negative priority를 적용하고 -hnp.pt 모델을 저장합니다.
  - nlp2025-1_part2/{NUM}-1e-5-paraphrase.pt
  - nlp2025-1_part2/{NUM}-1e-5-paraphrase-hnp.pt

모델의 test output은 predictions 폴더에 각각 저장되도록 하였습니다.
