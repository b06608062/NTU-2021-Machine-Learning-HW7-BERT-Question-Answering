# BERT Question Answering

## Overview

This project focuses on the **extractive question answering (QA)** task using the **BERT pre-trained language model**.
BERT (Bidirectional Encoder Representations from Transformers) is a transformer-based model that learns deep bidirectional contextual representations from large-scale unlabeled text through **masked language modeling (MLM)** and **next sentence prediction (NSP)**.

In an extractive QA setting, the model receives a **question** and a **context paragraph**, and it predicts the **start** and **end** positions of the answer span within the paragraph.
This approach allows the system to locate the precise textual span that answers the question, instead of generating new text.

**Dataset**
📦 [hw7_data.zip](https://drive.google.com/file/d/1NRglhYElrKjiLxuzvE3mA6oD-b8NhdRR/view?usp=share_link)

This work was part of the [ML2021 Spring – HW7 Kaggle Competition](https://www.kaggle.com/competitions/ml2021-spring-hw7).

---

## Experiment Setup

### Data

The dataset consists of three files:

- `hw7_train.json`
- `hw7_dev.json`
- `hw7_test.json`

Each record includes a **question** and its corresponding **paragraph**.
For the training and validation sets, the files also provide the **answer start and end character positions** in the paragraph text.

Each input sample was tokenized and formatted as:

```
[CLS] + question + [SEP] + paragraph + [SEP]
```

When a paragraph exceeded the maximum input length, a **sliding window** approach was applied with a stride of `doc_stride = 150` to ensure full coverage of possible answer spans.

---

### Model Architecture

We adopted and **fine-tuned** the **BERT for Question Answering** architecture from Hugging Face, based on the pre-trained model **`hfl/chinese-macbert-large`**.

- **Encoder:** BERT transformed the concatenated question and paragraph into contextualized token embeddings.

- **Prediction Head:** Two independent linear layers (or equivalently, two learned vectors) were applied on top of the final hidden states to compute:

  - **Start Logits** — the probability of each token being the start of the answer span.
  - **End Logits** — the probability of each token being the end of the answer span.

- The final answer was selected as the span `(start, end)` with the maximum combined logit score, ensuring that `start ≤ end`.

---

### Hyperparameters

| Parameter                 | Value         | Description                                                    |
| ------------------------- | ------------- | -------------------------------------------------------------- |
| `max_question_len`        | 49            | Maximum token length of the question                           |
| `max_paragraph_len`       | 460           | Maximum token length of the paragraph                          |
| **Total Sequence Length** | **512**       | `[CLS]` + question + `[SEP]` + paragraph + `[SEP]`             |
| `doc_stride`              | 150           | Step size for sliding windows over long paragraphs             |
| `Epochs`                  | 2             | Number of fine-tuning epochs                                   |
| `Learning Rate`           | 1e-4 / 2      | Initial learning rate                                          |
| `Batch Size`              | 4             | Number of examples per training step                           |
| `Gradient Accumulation`   | 16            | Simulates a large batch size for stability                     |
| `Optimizer`               | AdamW         | Decoupled weight decay for stable fine-tuning                  |
| `Scheduler`               | Linear decay  | Linearly decreases LR to 0 across all training steps           |
| `Loss Function`           | Cross Entropy | Token-level loss for **start** and **end** positions, averaged |

---

### Techniques Used

1. **Pre-trained Model Selection:**
   Selected **`hfl/chinese-macbert-large`**, a refined Chinese BERT variant that improved masking and correction objectives, enabling better contextual understanding for Chinese QA tasks.

2. **Optimized Window Strategy:**
   Maximized the paragraph window size (`max_paragraph_len = 460`) while keeping an overlap of roughly one-third of the window (`doc_stride = 150`).  
   This ensured that every potential answer span was captured across windows without missing boundary cases.

3. **Smart Preprocessing for Window Sampling:**
   To prevent the model from overfitting to the middle of the context (a common issue in sliding-window QA):

   - Randomly selected paragraph start positions during training.
   - Guaranteed that the full answer span was included in the sampled window.
   - Ensured that the answer never appeared at the very beginning of the window (reserved ~30 tokens), reflecting the intuition that relevant context usually preceded the answer.
   - Combined into the input format `[CLS] + question + [SEP] + paragraph + [SEP]`, padded to a total sequence length of 512.

4. **Gradient Accumulation:**
   Implemented gradient accumulation (`steps = 16`) to simulate a large effective batch size without exceeding GPU memory limits.  
   This stabilized parameter updates and often improved QA performance.

5. **FP16 Mixed Precision Training:**
   Used **half-precision (fp16)** with the `accelerate` library to increase training speed and reduce GPU memory usage without sacrificing accuracy.

6. **Learning Rate Scheduling:**
   Applied **linear learning rate decay** from the initial value (`1e-4 / 2`) down to zero across all training steps for smoother convergence.

7. **Regularization through Limited Epochs:**
   Used only **2 fine-tuning epochs**, which were sufficient for adapting the pre-trained model while avoiding overfitting on a relatively small dataset.

8. **Data Augmentation via Merging Sets:**
   Combined the **training** and **validation (dev)** sets into one larger dataset to maximize training data and improve generalization.

9. **Postprocessing Refinement:**
   Implemented a custom postprocessing stage to correct decoding errors and ensure text accuracy:

   - **[UNK] Token Handling:** Extracted answer spans directly from the original paragraph using token offset mapping instead of relying on decoded subwords, preventing `[UNK]` or tokenization artifacts.
   - **Masking Non-Answerable Tokens:** Enforced that only **paragraph tokens** could be selected by masking out `[CLS]`, `[SEP]`, question tokens, and **padding** using `token_type_ids` and `attention_mask`.
   - **Span Scoring:** For each sliding window, computed all possible `(start, end)` pairs within a `max_answer_len = 30` range and selected the span with the highest combined start–end score.
   - **Offset Correction:** Recomputed character-level start and end positions using the tokenizer’s offset map to precisely extract the answer from the paragraph.
   - **Evaluation Strategy (Multi-Window Inference):** Used overlapping sliding windows and aggregated their scores, selecting the **globally highest-confidence** span to improve recall on long paragraphs.
   - **Quote Balancing:** Added a small heuristic `balance_pairs()` function to ensure proper pairing of Chinese quotation marks 「」 and 《》 for cleaner output.
   - **Final Cleanup:** Removed redundant spaces and full-width spaces (`\u3000`) from the final answer strings.

10. **Ensemble Voting for Robustness:**
    Multiple fine-tuned models were trained with different random seeds and slightly varied configurations.  
    During inference, their predictions were aggregated using a **Hard Voting** ensemble method, where each model independently selected the most likely answer span, and the final output was determined by majority vote.  
    This ensemble strategy reduced randomness, improved prediction stability, and yielded approximately **+1–2% accuracy improvement** on test results.

---

## Results

| Metric               | Score        |
| :------------------- | :----------- |
| **Public Score**     | **0.87185**  |
| **Private Score**    | **0.86303**  |
| **Leaderboard Rank** | **4 / 1263** |

![This is an image](./result.png)
