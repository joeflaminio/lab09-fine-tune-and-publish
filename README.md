# Lab 09: Fine-Tune and Publish (Support Ticket Queue Classifier)

End-to-end 4-class support ticket routing pipeline (`billing`, `bike_fault`, `station`, `account`) comparing `most_common` and `tfidf_logreg` baselines against `distilbert/distilbert-base-uncased` (`head_only` vs. `full` fine-tuning) across sample sizes (`50`, `150`, `300`) and seeds (`42`, `100`, `202`).

## Deployment Status
Space: none, fallback used because a Hugging Face account is not available for hosting a Space or public Hub repository in this environment.

## Setup
- Create the environment: `conda env create -f environment.yml`
- Activate the environment: `conda activate lab09-fine-tune-and-publish`
- Install dependencies: `pip install -r requirements.txt -r requirements-dev.txt`

## How to Run the Pipeline and App
1. Run the multi-seed, multi-size grid: `python run_experiments.py`
2. Fine-tune and evaluate the chosen model (`distilbert_full`, `n=300`, `lr=5e-5`, 3 epochs) to populate `model/` and `reports/`: `python evaluate.py`
3. Launch the Gradio app (uses `MODEL` env var if set, otherwise local `model/`):
   - Default local model: `python app.py`
   - Custom/Hub model path: `MODEL="model" python app.py`
4. Open `http://127.0.0.1:7860` in a browser, enter a support message, and click **Classify Message** (or submit an empty box to test empty-input handling).
5. Run unit tests: `pytest -v`

## Local App Demo
![Gradio app demo](reports/app_demo.jpg)
