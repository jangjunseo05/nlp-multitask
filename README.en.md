# Multi-task NLP with GPT-2 — Sentiment Classification · Paraphrase Detection

[한국어](README.md)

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
* The committed `predictions/classification/base/full-model-sst-dev-out.csv` is from a different run than the figures above (macro F1 0.4495).
* Paraphrase detection applies PEFT LoRA to Hugging Face `GPT2Model`; the GPT-2 completed from the code skeleton is used for sentiment classification.

> The repository also contains code for the sonnet generation task.

### Differences from the submitted final report and slides
This README and the portfolio were written after re-checking the code and data in this repository, so some parts differ from the submitted report and slides.
- **Sentiment:** The report called it "rephrasing augmentation", but the sentences added to the training data are exact copies of existing ones, so it is described here as oversampling. The two-stage Cascade scored below a single model, so results are reported for the single model.
- **Sonnet generation:** Because of the training data format, the rhyme loss was found not to take effect during training, so the report's sonnet results are not included.

## Guide
Run `main.ipynb` in this repository in Colab or a local Jupyter environment. Running every cell from the top trains the Part-1 and Part-2 models, saves the model weights, and writes the test output CSVs.

Part-2 first installs `pronouncing` and `bert_score` (not used in Part-1). After a full run, each folder holds the model weights (`.pt`) and, in its `predictions` folder, the predictions on the test data as `.csv` files.

## Part-1
The fill-in-the-code assignment in the `nlp2025-1_part1` folder.

## Part-2
The assignment to improve model performance in the `nlp2025-1_part2` folder.
It produces 7 models in total (4 classifier models, 1 sonnet model, 2 paraphrase models) and 4 test outputs.
- Classifier
  - The base model is a single model without the cascade technique.
  - nlp2025-1_part2/sst-classifier_base.pt
  - nlp2025-1_part2/cfimdb-classifier_base.pt
  - nlp2025-1_part2/sst-classifier_cascade.pt
  - nlp2025-1_part2/cfimdb-classifier_cascade.pt
- Sonnet
  - nlp2025-1_part2/best_sonnet_generation.pt
- Paraphrase
  - Paraphrase models are saved with and without hard negative priority. The best model after 5 epochs is saved, then loaded to apply hard negative priority and saved as the -hnp.pt model.
  - nlp2025-1_part2/{NUM}-1e-5-paraphrase.pt
  - nlp2025-1_part2/{NUM}-1e-5-paraphrase-hnp.pt

Test outputs are saved in each `predictions` folder.
