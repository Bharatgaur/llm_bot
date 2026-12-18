# IndustryGPT Bot — Education Industry LLM Chatbot

A small domain chatbot for the Education and Training industry. It has two parts:

1. **A QLoRA fine-tune of TinyLlama-1.1B-Chat** on 58 education question-answer pairs, trained on a Google Colab T4 GPU (notebook included, with the outputs of a real run).
2. **A chatbot engine** (`src/chatbot.py`) with three modes: local fine-tuned model, Hugging Face API, and a rule-based fallback, plus a Streamlit app.

Built as the AlmaBetter capstone project 6 (NLP and LLM). This README states only what was measured or run; the last section lists what does not work or is not proven.

## Results (measured, one run on a Colab T4, 16 Dec 2026)

**Training**

| Item | Value |
|---|---|
| Base model | TinyLlama/TinyLlama-1.1B-Chat-v1.0, 4-bit NF4 |
| Trainable parameters | 4,505,600 of 1,104,553,984 (0.41%) |
| Epochs | 10 requested, 10 completed (early stopping did not trigger) |
| Optimizer steps / time | 40 steps, 84 seconds |
| Average training loss | 1.2559 |
| Validation loss / perplexity | 1.0515 / 2.86 |

Loss per epoch (training loss is the value logged at the last step of the epoch, so it is noisy):

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Train loss | 2.060 | 1.766 | 1.349 | 1.173 | 0.985 | 1.155 | 0.919 | 0.892 | 1.046 | 0.930 |
| Validation loss | 1.857 | 1.540 | 1.240 | 1.148 | 1.112 | 1.083 | 1.065 | 1.056 | 1.052 | 1.051 |

The curve is in `results/loss_curve.png`; raw numbers are in `results/training_metrics.json`.

**Evaluation: fine-tuned model vs the untouched base model**

Scored on the 5 held-out examples whose answer is not in the training set (the same prompts, greedy decoding, up to 300 new tokens).

| Metric | Fine-tuned | Base TinyLlama |
|---|---|---|
| ROUGE-1 F1 | 0.3755 | 0.3306 |
| ROUGE-2 F1 | 0.0818 | 0.0922 |
| ROUGE-L F1 | 0.2374 | 0.2297 |
| sacreBLEU | 6.80 | 3.14 |
| Average answer length | 58.6 words | 131.2 words |

Files: `results/evaluation_results.json`, `results/evaluation_predictions.csv`.

**How to read these numbers.** Five examples are far too few for a reliable score, so the table shows direction and not quality. ROUGE and BLEU measure word overlap with the reference answer; they do not measure whether an answer is correct. The perplexity is also optimistic: 2 of the 5 validation examples are paraphrased questions whose answer is identical to a training answer.

**What the answers show** (Step 5 of the notebook; full text is saved in the notebook outputs):

- Fine-tuning moved the style towards the short paragraph answers of the training data.
- It did not make the model reliably correct. For "What is Bloom's Taxonomy?" the fine-tuned answer credits the wrong authors and year; the learning-styles answer contains garbled terms; for an off-topic question about the 2018 football world cup the fine-tuned model gave a wrong winner while the base model answered correctly.
- The project-based learning, flipped classroom and Socratic method answers read as correct.

## Dataset

| Item | Value |
|---|---|
| Total pairs | 58 (47 hand-written expert answers plus paraphrased question variants) |
| Split | 51 train / 5 validation / 2 test |
| Training text | one chat-format text per pair: `<|system|> ... <|user|> question <|assistant|> answer` |
| Topics | pedagogy, assessment, curriculum design, EdTech, special education, teaching methods, student wellbeing |

Known data issues: 2 of the 5 validation answers duplicate a training answer, and re-running `src/preprocessing.py` produces train and validation files that differ from the committed ones (the augmentation is not seeded). The committed files in `data/processed/` are the ones used for training.

## Training setup (as run)

| Setting | Value |
|---|---|
| Method | QLoRA: 4-bit NF4 with double quantisation, LoRA r=16, alpha=32, dropout 0.05 on q, k, v, o projections |
| Optimiser settings | learning rate 2e-4, cosine schedule, 5% warmup, weight decay 0.01, max grad norm 0.3 |
| Batch | 4 per device x 4 accumulation steps = 16 |
| Sequence length | 512, fp16, seed 42 |
| Evaluation | validation loss after every epoch, best checkpoint kept, early stopping patience 3 |
| Libraries | torch 2.14.1 (cu130), transformers 5.27.1, trl 1.20.0, peft 0.22.0, accelerate 1.16.0, bitsandbytes 0.51.0, datasets 5.2.0, Python 3.13 |

## Repository layout

```
app/streamlit_app.py            Streamlit UI (runs in rule-based mode, see limitations)
data/raw, data/processed        47 raw pairs; train / val / test splits used for training
notebooks/edubot_colab_training.ipynb   Colab notebook with the outputs of the 16 Dec run
results/                        loss_curve.png, training_metrics.json,
                                evaluation_results.json, evaluation_predictions.csv
src/                            data_collection.py, preprocessing.py, fine_tuning.py,
                                chatbot.py, evaluation.py
tests/test_edubot.py            38 unit tests
research/                       course writing materials (see note below)
requirements.txt                OUTDATED pins (see limitations)
```

The trained adapter (`adapter_model.safetensors`, about 18 MB) is not committed; it is kept in Google Drive. To get an adapter, run the notebook.

## How to reproduce the training

1. Open `notebooks/edubot_colab_training.ipynb` in Google Colab and select **Runtime, Change runtime type, T4 GPU**.
2. Run the cells from top to bottom once. The install cell installs current library versions and checks them; the notebook clones this repository and trains on the committed data.
3. The adapter, loss curve and metrics are saved to `MyDrive/edubot_model` on Google Drive.

The Streamlit/ngrok cell and the Hugging Face push cell are optional and need tokens in Colab Secrets.

## Run the rule-based chatbot and tests locally

```bash
python src/chatbot.py              # terminal chat, rule-based fallback mode
python -m pytest tests -q          # 38 passed (checked 16 Dec 2026)
```

Without a model the bot answers from a built-in dictionary of 23 education topics. `python src/evaluation.py` evaluates this rule-based mode on the 2 test examples (ROUGE-1 F1 0.154, not the fine-tuned model).

## Known limitations and open issues

- **Not an accurate expert.** 51 training examples change style, not knowledge; the model can state wrong facts with confidence (see Results). Better versions would need more and cleaner data, retrieval from a trusted knowledge base, refusing off-topic questions, and grading answers for correctness and not only overlap.
- **Tiny evaluation.** 5 held-out examples; ROUGE-2 is slightly lower for the fine-tuned model.
- **The Streamlit app does not use the trained model.** It looks for `*.bin` files in `models/edubot_finetuned`, but a LoRA adapter is saved as `adapter_model.safetensors`, so the app starts in rule-based mode. `fine_tuning.py` also writes to `models/edubot_finetuned` while `chatbot.py` and older docs refer to `models/industrygpt_finetuned`. Connecting the adapter to the app is not done.
- **Rule-based matching is naive.** Keywords are matched as substrings, so for example "sel" matches "self" (a question about a "self driving system" returns the social-emotional learning answer).
- **`src/fine_tuning.py` and `requirements.txt` are outdated.** They pin 2024 library versions (for example transformers 4.40.1) that do not install on current Colab, and `fine_tuning.py` uses an argument those versions do not accept. The Colab notebook is the supported training path.
- **Local model and API modes were not run.** Only the rule-based mode and the tests were run locally; the code paths that load the adapter or call the Hugging Face API are untested.
- **`research/` files** (research paper, viva questions, video script) were written for the course; numbers in them predate the measured results above and may not match them.
- **No licence file** is included in this repository.
