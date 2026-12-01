# Lab 09: Fine-Tune and Publish (Support Ticket Queue Classifier)

End-to-end 4-class support ticket routing pipeline (`billing`, `bike_fault`, `station`, `account`) comparing `most_common` and `tfidf_logreg` baselines against `distilbert/distilbert-base-uncased` (`head_only` vs. `full` fine-tuning) across sample sizes (`50`, `150`, `300`) and seeds (`42`, `100`, `202`).

## Setup
- Create the environment: `conda env create -f environment.yml`
- Activate the environment: `conda activate lab09-fine-tune-and-publish`
- Install dependencies: `pip install -r requirements.txt -r requirements-dev.txt`

## Workflow
1. Run the multi-seed, multi-size grid: `python run_experiments.py`
2. Run the single-pass test & custom-40 evaluation and save confusion matrix: `python evaluate.py`
3. Launch the local Gradio app: `python app.py`
4. Run unit tests: `pytest`

## Publishing Fallback Note
Hugging Face Hub / Space publishing is not used because a Hugging Face account is not maintained for this lab. Model artifacts remain local in `model/` (gitignored), `MODEL_CARD.md` documents the model, and `app.py` runs locally.
