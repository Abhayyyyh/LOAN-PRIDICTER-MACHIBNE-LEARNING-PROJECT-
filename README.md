# LoanPredict AI — Loan Approval Prediction System

A machine learning project built in Google Colab that predicts loan approval status (`Y` / `N`) from applicant demographic and financial details, complete with an interactive `ipywidgets` UI inside the notebook.

## Features

- **Exploratory Data Analysis (EDA):** Dataset inspection, missing value checks, statistical summary, and loan status distribution plot.
- **Preprocessing & Feature Pipeline:**
  - Numeric features: median imputation (`SimpleImputer`) + scaling (`StandardScaler`)
  - Categorical features: most-frequent imputation (`SimpleImputer`) + one-hot encoding (`OneHotEncoder`)
- **Classification Model:** `RandomForestClassifier` (`n_estimators=200`, `class_weight="balanced"`, `random_state=42`) evaluated with accuracy score, classification report, and confusion matrix heatmap.
- **Interactive Prediction UI:** Built with `ipywidgets` and custom HTML/CSS inside Google Colab to enter applicant details and view predicted loan status and approval probability.

## Project Structure

- `Loan_Predicter.ipynb` — Google Colab / Jupyter notebook containing EDA, model training, evaluation, and interactive UI.
- `requirements.txt` — Python dependencies used in the notebook.

## Getting Started

### Option 1: Run in Google Colab
1. Open `Loan_Predicter.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Run the cells in order and upload your `train.csv` loan dataset when prompted (`files.upload()`).
3. Use the interactive **LoanPredict AI** widget form at the bottom of the notebook to test loan predictions.

### Option 2: Run Locally
```bash
pip install -r requirements.txt
jupyter notebook Loan_Predicter.ipynb
```
> **Note:** Place `train.csv` in the same directory as the notebook if running locally (and replace the `google.colab.files.upload()` cell with a local file read).

## Disclaimer

For educational use only. Predictions are not actual bank lending decisions.
