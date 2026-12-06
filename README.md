# Insulin Dosage Level Classification

Machine learning project that classifies insulin dosage level (No, Down, Steady, Up) using the Diabetes 130-US Hospitals dataset.

## Models
- Logistic Regression
- Decision Tree
- SVM
- Naive Bayes

All models are tuned with GridSearchCV and compared using accuracy, precision, recall and F1.

## Files
- Insulin_classification.ipynb: the full notebook (cleaning, training, comparison)

For educational use only.
## Team Members

| Name | GitHub Username | Role |
|---|---|---|
| Zeyad Gomaa | zeyaadd | Team leader |   
| Ahmed Reda |ahmedreda200006 | Data Preprocessing |
| Ahmed Ebrahim|AhmedHeaba101 | Data Cleaning |
| Ahmed Ayman|ahmmedaymaan5-bit | Naive Bayes + SVM |
## How to run

1. Download `diabetic_data.csv` from Kaggle: https://www.kaggle.com/datasets/razanihababdellatif/diabetes-hospital-readmission-dataset
2. Open `Insulin_classification.ipynb` (Logistic Regression + Decision Tree + GUI) or `Insulin_classification_2.ipynb` (SVM + Naive Bayes + GUI) in Google Colab using the "Open in Colab" button.
3. Upload `diabetic_data.csv` to the Colab files panel.
4. Run all cells from the top (Runtime > Run all).
5. The GUI is in the last cell of each notebook. Enter the values and press Predict.
