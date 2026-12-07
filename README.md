# Insulin Dosage Level Classification

Machine Learning course project — Helwan National University, Faculty of Computers and Information Technology (Fall semester, 2026/2027).

The project predicts the **insulin dosage level** decided for a diabetic patient during a hospital stay, from that encounter's clinical and demographic data. It is a 4-class classification problem:

| Class | Meaning |
|---|---|
| `No` | No insulin prescribed |
| `Down` | Insulin dose decreased |
| `Steady` | Insulin dose unchanged |
| `Up` | Insulin dose increased |

Everything is written in Python with pandas, scikit-learn, matplotlib and seaborn, and runs in Google Colab.

## Dataset

**Diabetes 130-US Hospitals for Years 1999-2008** — file `diabetic_data.csv`

- Source: <https://www.kaggle.com/datasets/razanihababdellatif/diabetes-hospital-readmission-dataset>
- 101,766 rows × 50 columns, one row per hospital encounter across 130 US hospitals.
- Target column: `insulin`, with the four values above.
- The classes are heavily imbalanced. Before cleaning: `No` 47,383 / `Steady` 30,849 / `Down` 12,218 / `Up` 11,316.

## Data cleaning and preparation

Both notebooks run the same pipeline on the same data, with `random_state=42`, so the two notebooks are directly comparable.

1. **Missing values.** Every `?` is converted to `NaN`, then columns with heavy missingness are dropped: `weight` (98,569 missing), `max_glu_serum` (96,420), `A1Cresult` (84,748), `medical_specialty` (49,949), `payer_code` (40,256). Identifier columns (`encounter_id`, `patient_nbr`) and the three high-cardinality diagnosis codes (`diag_1`, `diag_2`, `diag_3`) are dropped as well. Missing `race` is filled with `Unknown`. Remaining missing values: 0.
2. **Duplicates.** 6 duplicate rows removed. 101,766 → 101,760 rows.
3. **Constant columns.** `examide` and `citoglipton` have a single value for every row, so they are dropped. 50 → 38 columns.
4. **Target leakage.** `change` and `diabetesMed` summarize *all* diabetes medications, insulin included, so they would hand the model the answer. Both are dropped before modeling.
5. **Encoding.** The target is mapped to integers (`No`=0, `Down`=1, `Steady`=2, `Up`=3). Categorical features are one-hot encoded with `pd.get_dummies(drop_first=True)` → 74 features.
6. **Train/test split.** Stratified 80/20 split: 81,408 training rows, 20,352 test rows, same class proportions in both.
7. **Outliers.** Capped instead of deleted, using the *training* set bounds only (so no test information leaks in). IQR bounds for `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_diagnoses`; 99th percentile for the sparse count columns `number_outpatient`, `number_emergency`, `number_inpatient`.
8. **Scaling.** `StandardScaler` fitted on the training set and applied to both sets.

## Handling the class imbalance

- **Stratified split**, so the rare `Down` and `Up` classes keep their share in the test set.
- **`class_weight="balanced"`** on the models where imbalance hurts most: balanced Logistic Regression, Decision Tree, HistGradientBoosting and SVM. Balanced weights make the rare classes cost more during training instead of being ignored.
- **Macro-F1 as the tuning score** (`scoring="f1_macro"` in every `GridSearchCV`), so a model that only predicts the majority class does not win the search.
- **Macro-averaged metrics and ROC-AUC (one-vs-rest, macro)** for the final comparison, plus a **DummyClassifier baseline** (`most_frequent`) as the floor every model has to beat.

## Models and tuning

Every model is tuned with `GridSearchCV` (3-fold CV, scored by macro F1).

| Model | Notebook | Grid searched | Imbalance handling |
|---|---|---|---|
| Dummy baseline | 1 | none | none (reference point) |
| Logistic Regression | 1 | `C` ∈ {0.1, 1, 10} | none |
| Logistic Regression (balanced) | 1 | `C` ∈ {0.1, 1, 10} | `class_weight="balanced"` |
| Decision Tree | 1 | `max_depth` ∈ {5, 10, 15}, `min_samples_leaf` ∈ {1, 10} | `class_weight="balanced"` |
| HistGradientBoosting (bonus) | 1 | `max_iter` ∈ {100, 200}, `learning_rate` ∈ {0.05, 0.1} | `class_weight="balanced"` |
| SVM (RBF) | 2 | `C` ∈ {1, 10}, `kernel` = rbf | `class_weight="balanced"`, `probability=True` for ROC-AUC |
| Gaussian Naive Bayes | 2 | `var_smoothing` ∈ {1e-9, 1e-7, 1e-5} | none (no such parameter) |

The SVM is trained on a random 10,000-row sample of the training set (`random_state=42`), because the full 81,408 × 74 matrix is too slow for an RBF kernel with a grid search. It is still evaluated on the full test set.

## Results

All numbers below are from the last full run saved in the notebooks (test set of 20,352 rows, leak-free features).

### Notebook 1 — Logistic Regression, Decision Tree, HistGradientBoosting

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| Dummy (Baseline) | 0.466 | 0.116 | 0.250 | 0.159 | 0.500 |
| Logistic Regression | 0.479 | 0.355 | 0.295 | 0.271 | 0.655 |
| Logistic (Balanced) | 0.404 | 0.346 | 0.363 | 0.340 | 0.646 |
| Decision Tree (Balanced) | 0.383 | 0.341 | 0.356 | 0.329 | 0.632 |
| HistGradientBoosting (Balanced) | **0.435** | **0.384** | **0.406** | **0.380** | **0.692** |

Best grid settings found: Logistic Regression `C=10`; balanced Logistic Regression `C=0.1`; Decision Tree `max_depth=10, min_samples_leaf=1`; HistGradientBoosting `learning_rate=0.05, max_iter=200`.

### Notebook 2 — SVM and Naive Bayes

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| SVM (Balanced) | **0.389** | **0.340** | **0.358** | **0.334** | **0.650** |
| Naive Bayes | 0.115 | 0.283 | 0.250 | 0.058 | 0.546 |

Best grid settings found: SVM `C=1, kernel=rbf`; Naive Bayes `var_smoothing=1e-5`.

## Best model and why

**HistGradientBoosting (balanced)** is the final model. It has the best macro F1 (0.380) and the best ROC-AUC (0.692) of every model in the project, and it clears the Dummy baseline on macro F1, recall and ROC-AUC (the baseline still wins raw accuracy, 0.466 against 0.435, by predicting `No` for every row). It also gives the rare classes real recall: 0.39 for `Down` and 0.39 for `Up`, where plain Logistic Regression reaches 0.05 and 0.06 on the same two classes. Boosting fits the non-linear interactions between the clinical features that a linear model cannot capture.

Plain Logistic Regression has the highest *accuracy* (0.479), but almost all of that comes from predicting `No`. Its macro F1 is 0.271 and it misses the dose-change classes, which are the ones a doctor would care about. Accuracy is a misleading score on this dataset, which is why the choice is made on macro F1 and ROC-AUC.

Inside notebook 2, **SVM beats Naive Bayes** by a wide margin. Gaussian Naive Bayes assumes the features are independent given the class, and that assumption fails badly here (glucose, medication counts and prior visits are correlated). In this run it predicts `Up` for almost every case: accuracy 0.115, macro F1 0.058.

## Bonus work

- **Newer model version (+3).** `HistGradientBoostingClassifier` is the modern scikit-learn replacement for the classical Decision Tree / Gradient Boosting estimators: histogram-based binning, built-in handling of missing values and much faster training on wide data. It is tuned with `GridSearchCV` like every other model, and it ends up the best model in the project.
- **GUI (+2).** The last cell of notebook 1 launches a **Gradio** app (`demo.launch(share=True)`). The user picks an age group and moves sliders for days in hospital, lab procedures, medications, diagnoses, outpatient visits, inpatient visits and emergency visits; the card updates immediately with the predicted dose level and the probability of each of the four classes. It uses the tuned HistGradientBoosting model plus the fitted scaler, and it is labelled as an educational demo, not medical advice.

## Files

| File | What it is |
|---|---|
| `Insulin_classification_Lastversion_(notebook_1).ipynb` | **Final notebook 1**: cleaning, baseline, Logistic Regression, balanced Logistic Regression, Decision Tree, HistGradientBoosting, comparison table + chart, confusion matrix, Gradio GUI. |
| `Insulin_classification_2_lastversion_(notebook_2).ipynb` | **Final notebook 2**: same cleaning pipeline, SVM, Naive Bayes, comparison table + chart, confusion matrix. |
| `Insulin_classification.ipynb` | Earlier draft of notebook 1, kept for history. |
| `Insulin_classification_2.ipynb` | Earlier draft of notebook 2, kept for history. |

The two "Lastversion" notebooks are the submission. The earlier drafts are kept so the work in progress stays visible in the history; their numbers come from a different pipeline and are not comparable with the tables above.

## How to run

1. Get the data: download `diabetic_data.csv` from <https://www.kaggle.com/datasets/razanihababdellatif/diabetes-hospital-readmission-dataset>.
2. Open a notebook in Google Colab with the badge at the top of the file, or upload the `.ipynb` to <https://colab.research.google.com> (File → Upload notebook).
3. Upload `diabetic_data.csv` to the Colab files panel (folder icon on the left), next to the notebook. The notebooks read it with `pd.read_csv("diabetic_data.csv")`, so it must sit in `/content`.
4. Run everything: **Runtime → Run all**. A full run takes a few minutes, most of it the SVM grid search in notebook 2.
5. Notebook 1 ends with the Gradio GUI. The first run installs Gradio (`!pip -q install gradio`) and prints a public `*.gradio.live` link; open it, move the sliders and read the prediction card.
6. Nothing needs to be installed locally. The libraries used are pandas, numpy, matplotlib, seaborn, scikit-learn and gradio, all pre-installed in Colab except gradio.

## Team members

| Name | GitHub Username | Role |
|---|---|---|
| Zeyad Gomaa | zeyaadd | Team leader |
| Ahmed Reda | ahmedreda200006 | Data Preprocessing |
| Ahmed Ebrahim | AhmedHeaba101 | Data Cleaning |
| Ahmed Ayman | ahmmedaymaan5-bit | Naive Bayes + SVM |

All four members have commits in this repository.

## Notes

- The dataset is a public teaching dataset (1999-2008 encounters). The model is a course exercise and must not be used for medical decisions.
- Results depend on the exact scikit-learn version; numbers can shift slightly between versions.
