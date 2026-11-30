# Who gets admitted after an injury at 65+?

Machine learning coursework (6COSC017C, CW1, student 00017934).

People aged 65 and over often end up in the emergency department after a fall or another injury caused by an everyday product: floors, beds, stairs, chairs. Some go home the same day, others stay in hospital. This project predicts which of the two happens, using what NEISS records about the patient and the injury.

**Live app:** https://neiss-injury-admission-65plus.streamlit.app/

## Data

[NEISS](https://www.cpsc.gov/Research--Statistics/NEISS-Injury-Data) (National Electronic Injury Surveillance System) is collected by the U.S. Consumer Product Safety Commission from a sample of about 100 hospital emergency departments. It is a US government dataset in the public domain.

- `data/neiss2025.tsv` – all 410,201 cases from 2025
- `data/neiss2025.xlsx` – the code book (sheet `NEISS_FMT`) used to turn codes into labels
- `data/neiss_65plus_prepared.csv` – the cleaned table made by the notebook (97,099 patients aged 65+)

Target: `admitted` = 1 if the patient was admitted or transferred to another hospital, 0 if treated and released or held for observation. 33% of patients were admitted.

## What is in the repository

```
neiss-admission/
├── neiss_admission.ipynb   notebook: loading, EDA, data preparation, models, evaluation
├── app.py                  Streamlit app (menu)
├── utils.py                shared functions for the app
├── pages/                  the six pages of the app
├── .streamlit/config.toml  app colours
├── data/                   raw data and the prepared CSV
├── models/                 final model and result tables saved by the notebook
├── requirements.txt
├── Dockerfile
└── LICENSE
```

## Results

Four models were tuned with 5-fold cross-validation (scoring = F1): logistic regression, decision tree, random forest and XGBoost. XGBoost was chosen on the validation set and then simplified to 9 features. Results on the test set (19,420 patients, used once at the end):

| Model | Recall | Precision | F1 | ROC-AUC | Accuracy |
|---|---|---|---|---|---|
| Baseline (always "went home") | 0.000 | 0.000 | 0.000 | 0.500 | 0.670 |
| Logistic Regression | 0.693 | 0.525 | 0.598 | 0.768 | 0.692 |
| Decision Tree | 0.681 | 0.532 | 0.597 | 0.769 | 0.697 |
| Random Forest | 0.660 | 0.578 | 0.616 | 0.787 | 0.729 |
| **XGBoost (final)** | **0.685** | **0.558** | **0.615** | **0.787** | **0.717** |

The final model finds about two thirds of the patients who were admitted. The strongest signals are the diagnosis (especially fractures), the body part (upper leg, lower trunk) and the product. NEISS records the injury but not the patient's health, which limits how well admission can be predicted.

## Run the app on your computer

Python 3.12 is recommended, because the model was trained with it.

```
pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at http://localhost:8501.

## Run with Docker

```
docker build -t neiss-app .
docker run -p 8501:8501 neiss-app
```

Then open http://localhost:8501. The raw NEISS files are left out of the image (see `.dockerignore`), the app only needs the prepared CSV and the `models` folder.

## Reproduce the model

Open `neiss_admission.ipynb` and run all cells (Restart, then Run All). The notebook reads the raw files in `data/` and writes `data/neiss_65plus_prepared.csv` and everything in `models/`. The grid search part takes a while.

## License

The code is under the MIT License (see `LICENSE`). The NEISS data is public domain. The app is a coursework project and not a medical tool.