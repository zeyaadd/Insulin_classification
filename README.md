# Insulin Dosage Level Classification

**Submission notebook: [`Insulin_Classification_lastversion.ipynb`](https://github.com/zeyaadd/Insulin_classification/blob/main/Insulin_Classification_lastversion.ipynb)**

That one file at the top of the repository is the whole submission. Nothing in `previous_versions/` is part of it.

Machine Learning course project, Helwan National University, Faculty of Computers and Information Technology, fall semester 2026/2027.

The project predicts the insulin dose decision recorded for a diabetic patient during a hospital stay, from that encounter's clinical and demographic data. It is a four-class classification problem:

| Class | Meaning |
|---|---|
| `No` | no insulin prescribed |
| `Down` | dose decreased |
| `Steady` | dose unchanged |
| `Up` | dose increased |

The notebook runs the whole project in one pass: one cleaning pipeline, the four required models, the bonus model and the GUI.

## Dataset

`diabetic_data.csv`, the Diabetes 130-US Hospitals dataset for years 1999-2008 (101,766 encounters, 50 columns), with its code book `IDS_mapping.csv`.

- Source: <https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008>
- Target: the `insulin` column, with the four values above.
- The classes are uneven: `No` 47,383, `Steady` 30,849, `Down` 12,218, `Up` 11,316.
- The notebook downloads both files from UCI itself, so nothing has to be uploaded by hand.

## Cleaning and preparation

1. **Missing values.** `?` becomes `NaN`. Five heavily missing columns are dropped (`weight` 98,569 missing, `max_glu_serum` 96,420, `A1Cresult` 84,748, `medical_specialty` 49,949, `payer_code` 40,256), together with the two identifiers (`encounter_id`, `patient_nbr`), the three diagnosis codes (`diag_1`, `diag_2`, `diag_3`) and `discharge_disposition_id`, which is recorded at the end of the stay and would leak the outcome. Missing `race` is filled with `Unknown`. 50 columns become 39, with no missing values left.
2. **Duplicates.** 18 duplicate rows removed: 101,766 to 101,748 rows.
3. **Constant columns.** `examide` and `citoglipton` hold one value in every row, so they are dropped.
4. **Target leakage.** `change` and `diabetesMed` are dropped. They summarize all diabetes medications, insulin included, so they hand the model the answer.
5. **IDS mapping.** `admission_type_id`, `admission_source_id` and `discharge_disposition_id` are translated from raw codes into readable labels with `IDS_mapping.csv` before encoding, so the model sees what a code means instead of a number.
6. **Encoding.** The target is mapped to 0-3 and the categorical columns are one-hot encoded (`drop_first=True`), which gives 92 features.
7. **Split.** Stratified 80/20 with `random_state=42`: 81,398 training rows and 20,350 test rows, same class proportions in both.
8. **Outliers.** Capped instead of deleted, using training-set bounds only: IQR bounds on the five numeric columns and the 99th percentile on `number_outpatient`, `number_emergency` and `number_inpatient`.
9. **Scaling.** `StandardScaler` fitted on the training set and applied to both sets.

The uneven classes are handled with `class_weight="balanced"` on Logistic Regression, Decision Tree, SVM and the bonus model, a stratified split, and macro-F1 as the tuning score so a model that only predicts `No` cannot win a grid search.

## Models and tuning

Every model is tuned with `GridSearchCV` (`cv=3`, `scoring="f1_macro"`).

| Model | Grid searched | Best settings found | Imbalance |
|---|---|---|---|
| Logistic Regression | `C` in 0.1, 1, 10 | `C=10` | `class_weight="balanced"` |
| Decision Tree | `max_depth` in 5, 10, 15; `min_samples_leaf` in 1, 10 | `max_depth=10`, `min_samples_leaf=10` | `class_weight="balanced"` |
| SVM (RBF) | `C` in 1, 10 | `C=10` | `class_weight="balanced"`, `probability=True` for ROC-AUC |
| Gaussian Naive Bayes | `var_smoothing` in 1e-9, 1e-7, 1e-5 | `var_smoothing=1e-5` | no such parameter |
| HistGradientBoosting (bonus) | `max_iter` in 100, 200; `learning_rate` in 0.05, 0.1 | `learning_rate=0.1`, `max_iter=100` | `class_weight="balanced"` |

The SVM is fitted on a random 10,000-row sample of the training set, because an RBF kernel with a grid search on 81,398 rows is too slow for Colab. It is still scored on the full test set.

## Results

All five models on the same 20,350-row test set, sorted by macro F1.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| HistGradientBoosting (bonus) | **0.434** | **0.382** | **0.404** | **0.376** | **0.688** |
| Logistic Regression (balanced) | 0.415 | 0.360 | 0.377 | 0.352 | 0.662 |
| SVM (balanced) | 0.406 | 0.347 | 0.363 | 0.344 | 0.652 |
| Decision Tree (balanced) | 0.371 | 0.344 | 0.357 | 0.315 | 0.632 |
| Gaussian Naive Bayes | 0.134 | 0.348 | 0.260 | 0.094 | 0.553 |

## Best model and why

**HistGradientBoosting** has the best macro F1 (0.376) and the best ROC-AUC (0.688) of the five, so the notebook builds the confusion matrix and the GUI on it. Among the four required models, balanced Logistic Regression is the best (macro F1 0.352), with SVM just behind (0.344).

Accuracy is a misleading score on this dataset. Answering `No` for every row scores 0.466, higher than any model here, so the comparison is made on macro F1 and ROC-AUC instead. The balanced models and the booster keep recall usable on the two rare classes; plain accuracy does not.

Gaussian Naive Bayes is the weak model (accuracy 0.134, macro F1 0.094). It assumes the features are independent given the class, and that fails here, where glucose measures, medication counts and previous visits move together.

## Bonus work

- **Newer model version (+3).** `HistGradientBoostingClassifier` is the newer histogram-binned implementation of tree boosting in the same scikit-learn library as the Decision Tree: it bins the features, handles missing values natively and trains much faster on wide data. It is tuned and scored exactly like the other four models and is shown in the same comparison table, marked as bonus.
- **GUI (+2).** The last cell starts a Gradio app. The user picks an age group and moves sliders for days in hospital, lab procedures, medications, diagnoses, outpatient, inpatient and emergency visits, and the card updates on every change with the predicted dose level and the probability of each class. It uses the winning model and the fitted scaler from the same run, and it is labelled as an educational demo, not medical advice.

## Requirements map

The notebook numbers its own sections in the code comments, 1 to 9.

| Requirement from the project sheet | Where in the notebook |
|---|---|
| Large, real, messy dataset | section 2, loading `diabetic_data.csv` and `IDS_mapping.csv` |
| Missing values, duplicates, outliers | sections 4, 5 and 6 |
| Uneven classes | section 3 (class distribution) and `class_weight="balanced"` in section 7 |
| Encoding and scaling | sections 5 and 6 |
| Every classification model studied | section 7, one block per model |
| GridSearchCV tuning | section 7, `cv=3` and `scoring="f1_macro"` |
| Accuracy, Precision, Recall, F1, ROC-AUC | section 8, comparison table |
| Best model with a reason | section 8 picks the winner by macro F1, and the markdown cell under it gives the reason |
| Bonus +3: newer model version | section 7, HistGradientBoosting |
| Bonus +2: simple GUI | section 9, the Gradio screen |

## Files

| File | What it is |
|---|---|
| `Insulin_Classification_lastversion.ipynb` | **The submission.** The complete notebook: cleaning, the four required models plus the bonus model, comparison table and chart, confusion matrix, Gradio GUI. |
| `previous_versions/` | Not the submission. The earlier split version: `previous_versions/Insulin_classification_Lastversion_(notebook_1).ipynb` (Logistic Regression, Decision Tree, HistGradientBoosting, GUI) and `previous_versions/Insulin_classification_2_lastversion_(notebook_2).ipynb` (SVM, Naive Bayes). |

Only the notebook at the root is graded. The two notebooks inside `previous_versions/` are the older split version, kept so the work is not lost; their pipeline differs slightly, so their scores do not match the table above.

## How to run

1. Open `Insulin_Classification_lastversion.ipynb` in Google Colab with the badge at the top, or upload it to <https://colab.research.google.com>.
2. Choose **Runtime, then Run all**. The second code cell downloads `diabetic_data.csv` and `IDS_mapping.csv` from UCI, so there is nothing to upload.
3. A full run takes a few minutes; the SVM grid search is the slow part.
4. The copy in this repository is already executed, and its outputs are saved in the file, so the tables and charts can be read on GitHub without running anything.
5. The last cell installs Gradio and prints a temporary `*.gradio.live` link for the demo.

## Team

| Name | Model | Responsibility | GitHub |
|---|---|---|---|
| زياد جمعه | Decision Tree | Team leader; dataset selection and documentation | zeyaadd |
| أحمد ناصر | HistGradientBoosting (bonus) | GitHub repository, final comparison table and best-model justification |ahmed1nasserr|
| إبراهيم سامح | Logistic Regression | GridSearchCV tuning rule for all models | Ibrahem916 |
| زياد محمد | SVM (RBF) | GUI bonus (Gradio screen) |zeiadm2222-sketch |
| أحمد أيمن | Naive Bayes | Evaluation metrics for all models | ahmmedaymaan5-bit |
| أحمد ابراهيم | Data cleaning & pre-processing | scalling and outlier and imbalance | AhmedHeaba101 |
| أحمد رضا | Data cleaning & pre-processing| (missing values, duplicates,encoding) | ahmedreda200006 |

## Notes

- The data is a public teaching dataset of 1999-2008 encounters. The model is a course exercise and must not be used for medical decisions.
- The numbers above come from the run stored in the notebook. A different scikit-learn version can shift them slightly.
