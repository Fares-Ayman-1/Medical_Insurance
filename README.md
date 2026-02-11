#  Medical Insurance Cost Prediction

[![Python](https://img.shields.io/badge/python-3.10-blue?logo=python)](https://www.python.org/)  
[![NumPy](https://img.shields.io/badge/numpy-1.26-blue?logo=numpy)](https://numpy.org/)  
[![pandas](https://img.shields.io/badge/pandas-2.1.1-blue?logo=pandas)](https://pandas.pydata.org/)  
[![Matplotlib](https://img.shields.io/badge/matplotlib-3.8-blue?logo=matplotlib)](https://matplotlib.org/)  
[![Seaborn](https://img.shields.io/badge/seaborn-0.12-blue?logo=seaborn)](https://seaborn.pydata.org/)  
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-blue?logo=scikit-learn)](https://scikit-learn.org/)  

This project predicts **individual medical insurance charges** using demographic and lifestyle data. It demonstrates a complete **machine learning workflow**: data exploration, cleaning, feature engineering, model training, evaluation, and deployment via **Streamlit**.

> ⚠️ This model is for **educational and demonstration purposes only**. Do **not** use it for real insurance pricing or medical decisions.

---

## Project Overview

- **Objective:** Predict insurance charges based on age, gender, BMI, children, smoking status, and region.
- **Model:** Linear Regression
- **Pipeline:** EDA → Preprocessing → Model Training → Serialization → Deployment
- **Dataset:** `data/insurance.csv` (~1,300 samples, structured tabular data)
- **Preprocessing:** OneHotEncoder for categorical features, StandardScaler for numeric features
- **Outlier Handling:** Outliers removed for better model performance

---

## Project Structure

```

Insurance_Project/
│
├─ data/
│   ├─ insurance.csv
│   └─ data_cleaned.csv
│
├─ figures/
│   ├─ univariate/
│   │   ├─ age_distribution.png
│   │   ├─ bmi_distribution.png
│   │   ├─ children_distribution.png
│   │   ├─ region_count.png
│   │   ├─ sex_count.png
│   │   └─ smoker_count.png
│   ├─ bivariate/
│   │   ├─ charges_vs_region.png
│   │   ├─ charges_vs_sex.png
│   │   └─ charges_vs_smoker.png
│   └─ multivariate/
│       ├─ bmi_vs_charges_smoker.png
│       └─ correlation_heatmap.png
│
├─ src/
│   └─ app.py
│
├─ workspace/
│   ├─ notebook.ipynb
│   ├─ model.py
│   └─ model.pkl
│
└─ workflow.png

````

Repository link: [GitHub Repo](https://github.com/Fares-Ayman-1/Medical_Insurance.git)

---

## Workflow

![Workflow](workflow.png)

1. **Data Exploration:** `notebook.ipynb` for EDA and cleaning  
2. **Model Training:** `model.py` applies encoding, scaling, and trains Linear Regression  
3. **Model Serialization:** `model.pkl` saved for deployment  
4. **Deployment:** `app.py` uses Streamlit for interactive predictions

---

## Figures Preview

### Univariate Analysis
| Age | BMI | Children | Region | Sex | Smoker |
|-----|-----|----------|--------|-----|--------|
| ![Age](figures/univariate/age_distribution.png) | ![BMI](figures/univariate/bmi_distribution.png) | ![Children](figures/univariate/children_distribution.png) | ![Region](figures/univariate/region_count.png) | ![Sex](figures/univariate/sex_count.png) | ![Smoker](figures/univariate/smoker_count.png) |

### Bivariate Analysis
| Charges vs Region | Charges vs Sex | Charges vs Smoker |
|------------------|----------------|------------------|
| ![Region](figures/bivariate/charges_vs_region.png) | ![Sex](figures/bivariate/charges_vs_sex.png) | ![Smoker](figures/bivariate/charges_vs_smoker.png) |

### Multivariate Analysis
| BMI vs Charges & Smoker | Correlation Heatmap |
|-------------------------|-------------------|
| ![BMI vs Charges](figures/multivariate/bmi_vs_charges_smoker.png) | ![Correlation](figures/multivariate/correlation_heatmap.png) |

---

## Input Features

| Feature   | Type        | Description |
|-----------|-------------|-------------|
| age       | Numeric     | Age of primary beneficiary |
| sex       | Categorical | Gender (male / female) |
| bmi       | Numeric     | Body Mass Index |
| children  | Numeric     | Number of dependents |
| smoker    | Categorical | Smoking status (yes / no) |
| region    | Categorical | Residential region |

**Output:** Predicted insurance charge (float)

---

## Model Details

- **Type:** Linear Regression
- **Initialization:** Trained from scratch
- **Encoding:** OneHotEncoder for categorical features
- **Scaling:** StandardScaler for numeric features
- **Evaluation Metrics:** R², RMSE, MAE (fill actual values if available)
- **Limitations:** Assumes linear relationships, limited dataset, higher errors for extreme BMI/age

---

## Installation & Usage

### Install Dependencies

```bash
git clone https://github.com/Fares-Ayman-1/Medical_Insurance.git
cd Medical_Insurance
````

### Run EDA & Cleaning

```bash
jupyter notebook workspace/notebook.ipynb
```

### Train Model

```bash
python workspace/model.py
```

* Generates `model.pkl` after preprocessing and training

### Launch Streamlit App

```bash
streamlit run src/app.py
```

* Open the local URL in your browser
* Input features to get predicted insurance charges

---

## Evaluation & Fairness

* **Subgroup errors:** Higher for smokers with high BMI and older individuals (>60)
* **Fairness:** Qualitative assessment only, no explicit bias mitigation
* **Ethics:** Sensitive health indicators; model is educational only

---

## Reproducibility

1. Run `workspace/notebook.ipynb` → clean and explore data
2. Run `workspace/model.py` → train and save model
3. Run `src/app.py` → launch Streamlit app

---

## Contributing

* Fork the repo and submit pull requests
* Ensure all notebooks and scripts run without errors
* Maintain clear documentation and comments

---

## Contact

For questions, suggestions, or feedback, reach out to **Fares Ayman**


