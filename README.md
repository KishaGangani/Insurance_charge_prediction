# Insurance Charge Prediction

A machine learning regression project that predicts annual **medical insurance charges** using **Lasso Regression**, domain-driven **interaction features**, and **5-fold cross-validation (`LassoCV`)** for regularization tuning.

## Project Structure

```text
Insurance_charge_prediction/
├── code/
│   └── Incurance_charge_prediiction.ipynb   # Feature engineering, Lasso & LassoCV modeling
├── data/
│   └── insurance.csv                        # Medical insurance cost dataset (1,338 rows)
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset Overview

- **File:** `data/insurance.csv`
- **Records:** 1,338 individuals, 7 columns (`age`, `sex`, `bmi`, `children`, `smoker`, `region`, target `charges`)

## Feature Engineering & Preprocessing

1. **Binary Mapping:**
   - `sex`: `female → 0`, `male → 1`
   - `smoker`: `no → 0`, `yes → 1`
2. **One-Hot Encoding:** `region` encoded into binary indicator columns (`drop_first=False`).
3. **Interaction Features:**
   - `age_smoker = age * smoker`
   - `bmi_smoker = bmi * smoker`
4. **Train/Test Split:** 80/20 split (`random_state=42`).

## Model Performance

| Model | Alpha (`α`) | Test MSE | Approx. Test RMSE |
| --- | :---: | :---: | :---: |
| **Lasso Regression** | `0.3` | `20,920,498.94` | `~$4,573.89` |
| LassoCV (5-fold CV) | `0.001` *(selected)* | `20,922,596.53` | `~$4,574.12` |

`LassoCV` searched over `[0.001, 0.1, 1, 2, 5, 10, 20, 30, 40, 50, 100]` with `cv=5` and `max_iter=1000`.

## Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/KishaGangani/Insurance_charge_prediction.git
   cd Insurance_charge_prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Open the notebook**
   ```bash
   jupyter notebook code/Incurance_charge_prediiction.ipynb
   ```

> **Notebook note:** Cell 2 reads `pd.read_csv("insurance.csv")`. If running from `code/`, update that path to `../data/insurance.csv`.

## Future Improvements

- Add `StandardScaler` inside a `Pipeline` so the L1 penalty treats all features equally.
- Report `R²` and `MAE` alongside `MSE` / `RMSE`, and benchmark against Ridge, ElasticNet, and Gradient Boosting regressors.

## Author

- **Kisha Gangani** — [@KishaGangani](https://github.com/KishaGangani)
