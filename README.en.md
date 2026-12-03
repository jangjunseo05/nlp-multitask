# Multi-task NLP with GPT-2 — Sentiment Classification · Paraphrase Detection

## 📌 Project Overview
For an NLP course assignment, I completed a GPT-2 code skeleton by filling in its core operations (self-attention, transformer layer, AdamW, etc.), then fine-tuned it with a different technique for each task.

## 🛠️ Techniques by Task

### 1️⃣ Sentiment Classification (SST-5)
- Duplicated sentences of the three small classes (very negative, neutral, very positive) in the training data to bring each class to about the average size (oversampling, 8,544 → 9,664).
- Also tested a two-stage Joint-Cascade classifier, but it scored below a single model (macro F1 0.424 vs 0.440), so the single model was kept.

### 2️⃣ Paraphrase Detection (Quora)
- Trained only 0.65% of all parameters with LoRA (r=8).
- Also tested Hard Negative retraining (one more epoch on confidently wrong examples, confidence > 0.7, mixed with some low-confidence correct ones), but it scored below the baseline.

## 📊 Results (dev)
* **Sentiment:** SST-5 macro F1 0.411 → 0.440 (oversampling), accuracy 0.461 → 0.451
* **Paraphrase:** LoRA accuracy 0.829

> The repository also contains code for the sonnet generation task.

### Differences from the submitted final report and slides
This README and the portfolio were written after re-checking the code and data in this repository, so some parts differ from the submitted report and slides.
- **Sentiment:** The report called it "rephrasing augmentation", but the sentences added to the training data are exact copies of existing ones, so it is described here as oversampling. The two-stage Cascade scored below a single model, so results are reported for the single model.
- **Sonnet generation:** Because of the training data format, the rhyme loss was found not to take effect during training, so the report's sonnet results are not included.

## Guide
이 저장소의 `main.ipynb`를 Colab 또는 로컬 Jupyter 환경에서 실행하여 프로젝트를 확인할 수 있습니다.<br>
main.ipynb 파일에 들어가서 위부터 Shift + Enter만 입력하면 Part-1부터 Part-2까지 모델의 학습, 모델 가중치 저장, test output csv 저장을 진행하도록 jupyter notebook을 작성했습니다.

Part-2에서 사용되는 pronouncing, bert_score를 install하고 시작합니다. (Part-1에서는 활용하지 않습니다.)
해당 주피터 노트북을 모두 실행시키면 각 폴더에 각 모델의 .pt파일(모델 가중치)과 test 데이터에 대한 예측 파일이 각 폴더 내의 predictions 폴더에 .csv 파일 형태로 저장됩니다.

> 현재 저장소에 포함된 결과물은 디버깅 목적으로 임의의 데이터와 하이퍼파라미터로 실험한 산출물입니다.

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
