 # 🏐 AI-Based Volleyball Match Winner Prediction

A complete Python + Streamlit machine-learning project that compares:

- Logistic Regression
- Decision Tree
- Random Forest
- SVM
- XGBoost

The best-performing model on the test set is saved and used by the Streamlit dashboard.

## 1. Requirements

- Python 3.10+ recommended
- VS Code
- Internet connection for installing Python packages

## 2. Open the project

Open the `Volleyball-ML` folder in VS Code.

## 3. Create virtual environment

### Windows PowerShell

```powershell
python -m venv venv
venv\Scripts\activate
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate again.

## 4. Install packages

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Train the models

```powershell
python train_model.py
```

This creates:

```text
model/
├── volleyball_model.pkl
├── features.pkl
├── model_results.pkl
└── model_info.pkl
```

## 6. Start the dashboard

```powershell
python -m streamlit run app.py
```

Open the local address shown in the terminal, normally:

```text
http://localhost:8501
```

## 7. Dataset

The included `dataset/volleyball_matches.csv` contains 500 synthetic matches so that the project can be tested immediately.

It is NOT a real-world volleyball dataset.

For meaningful predictions, replace it with real historical data. The CSV should contain these columns:

```text
team_a
team_b
team_a_attack
team_b_attack
team_a_blocks
team_b_blocks
team_a_aces
team_b_aces
team_a_digs
team_b_digs
team_a_errors
team_b_errors
team_a_win_rate
team_b_win_rate
winner
```

## 8. Important ML limitation

The model must use information that was available BEFORE the target match. Do not use statistics recorded after or during the target match as input features, otherwise data leakage can make the model appear unrealistically accurate.

For a serious version, use rolling/pre-match statistics such as previous 5-match averages and time-based train/test evaluation.

## 9. Project flow

```text
Historical Match Data
        ↓
Data Cleaning
        ↓
Feature Engineering
        ↓
Train/Test Split
        ↓
5 ML Models
        ↓
Model Comparison
        ↓
Best Model
        ↓
Saved .pkl Model
        ↓
Streamlit Dashboard
        ↓
Winning Probability + Winner
```
