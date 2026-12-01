# Model Card: Support Ticket Queue Classifier (`distilbert_full`)

## Model Details
* **Base checkpoint**: `distilbert/distilbert-base-uncased`
* **Fine-tuning mode**: Full fine-tuning (`distilbert_full`, all body and classification head parameters trainable)
* **Task**: 4-class text classification for rider support messages (`billing`, `bike_fault`, `station`, `account`)
* **Training configuration**: `n=300` stratified training rows (drawn from the 720-row `train` split of a 60/20/20 split on `make_tickets()`), `seed=42`, learning rate `5e-5`, 3 epochs, batch size `16`, dynamic batch padding with `max_length=96`, and `attn_implementation="eager"`.

## Intended Use & Limitations
* **Intended use**: Routing incoming rider support messages into one of four queues (`billing`, `bike_fault`, `station`, `account`) to assist a support triage workflow.
* **Out-of-scope / Limitations**:
  * Trained on synthetic/generated support tickets (`tickets_data.py`), which may not capture every real-world phrasing or edge case.
  * Roughly 11.3% of generated messages are vague (e.g., *"This happened again today."* or *"Nothing works the way it should."*), where the true queue cannot be reliably inferred from text alone.
  * Multi-topic messages or docking/slot descriptions with bike hardware words can occasionally confuse `station` and `bike_fault` (for example, `"Green light never came on when I pushed my bike into slot 6 at St George."` was predicted as `bike_fault` instead of `station`).
  * Not intended for safety-critical, legal, or autonomous decision-making without human review.

## Evaluation Summary
* **Validation grid (`n=300`, 3 seeds mean)**: `distilbert_full` achieved `0.8972` accuracy and `0.8951` macro F1, outperforming `tfidf_logreg` (`0.8750` accuracy, `0.8748` macro F1), `distilbert_head_only` (`0.7500` accuracy, `0.7438` macro F1), and `most_common` (`0.2917` accuracy, `0.1129` macro F1).
* **Held-out test set (`n=240`, single pass, `seed=42`, `n=300`)**: `distilbert_full` scored `0.8542` accuracy and `0.8480` macro F1 (compared to `tfidf_logreg` at `0.8375` accuracy and `0.8414` macro F1).
* **Custom 40-message set (`data/own_messages.csv`, single pass)**: `distilbert_full` scored `39/40` (`0.9750` accuracy, `0.9749` macro F1).
