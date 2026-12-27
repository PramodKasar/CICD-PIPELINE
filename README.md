# 🔁 CI/CD Pipeline for Machine Learning

[![Model Training CICD](https://github.com/PramodKasar/CICD-PIPELINE/actions/workflows/test.yaml/badge.svg)](https://github.com/PramodKasar/CICD-PIPELINE/actions/workflows/test.yaml)

A GitHub Actions pipeline that automatically trains and evaluates models on the Iris dataset, then posts the results with CML (Continuous Machine Learning).

## Tech stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)

| Area | Technology |
|---|---|
| Language | Python 3.11 |
| CI/CD | GitHub Actions |
| Reporting | CML |
| Machine learning | scikit-learn |
| Data and charts | NumPy, pandas, Matplotlib, Seaborn |

## Pipeline

```mermaid
flowchart LR
    A[Push to main<br>or pull request] --> B[Set up environment]
    B --> C[Train and evaluate]
    C --> D[Build report]
    D --> E[Post CML comment]
    E --> F[Upload artifacts]
```

- **Pull requests:** the report is posted as a comment on the pull request.
- **Pushes to `main`:** the report is posted as a comment on the commit.
- **Artifacts:** `scores.txt`, `ConfusionMatrix.png` and `FeatureImportance.png` are saved as `Model-Training-Results`.

## Model training

`train_model.py`:

1. Loads 150 samples from `iris.csv`.
2. Adds sepal and petal length-to-width ratios.
3. Makes a stratified 80/20 train/test split.
4. Trains Logistic Regression and Random Forest models.
5. Saves the scores, a confusion matrix (Logistic Regression) and a feature importance chart (Random Forest).

## Results

| Model | Train accuracy | Test accuracy | F1 score |
|---|---|---|---|
| Logistic Regression | 71.67% | 70.00% | 0.624 |
| Random Forest | 100.00% | 96.67% | 0.967 |

Logistic Regression uses very strong regularization (`C=0.0001`), which likely explains its lower scores. The test set has only 30 samples, and results may vary with library versions.

## Run locally

```bash
git clone https://github.com/PramodKasar/CICD-PIPELINE.git
cd CICD-PIPELINE

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
python train_model.py
```

## Project structure

```
├── .github/workflows/test.yaml   # CI/CD workflow
├── iris.csv                      # Dataset
├── train_model.py                # Training and evaluation
└── requirements.txt              # Dependencies
```

## Use it in your own fork

1. Fork the repository and enable workflows in the **Actions** tab.
2. Make a change and push it, or open a pull request.
3. Check the workflow run for the report and artifacts.

The workflow uses GitHub’s built-in `GITHUB_TOKEN`, so you do not need to add a secret. Pull requests from forks get a read-only token, so posting the comment may fail.

## Author

Created by [Pramod Kasar](https://github.com/PramodKasar).
