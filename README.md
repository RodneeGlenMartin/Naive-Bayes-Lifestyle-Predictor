# Naive Bayes Lifestyle Health Predictor

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red)

A from-scratch **Naive Bayes** classification model that predicts whether a person's lifestyle is **Healthy** or **Unhealthy** based on five everyday factors:

| Factor | Possible Values |
|---|---|
| **Exercise** | None, Regular, Sometimes |
| **Diet** | Balanced, Junk Food |
| **Sleep** | Enough, Less |
| **Stress Management** | Effectively, Overwhelmed, Struggling |
| **Hydration** | 8+ glasses, <8 glasses, Not tracked |

> **Note:** The model is trained on a small survey dataset (18 respondents). Accuracy scales with data volume — a larger dataset would yield more reliable predictions.

---

## Project Structure

```
├── app.py                        # Streamlit interactive predictor
├── graph.py                      # Chart generation script
├── Lifestyle Evaluation.xlsx     # Raw survey data
├── charts/
│   ├── lifestyle_evaluation_chart.png
│   ├── data_preparation_chart.png
│   └── naive_bayes_chart.png
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Clone the Repository

```bash
git clone https://github.com/<your-username>/Naive-Bayes-Lifestyle-Predictor.git
cd Naive-Bayes-Lifestyle-Predictor
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

### Individual packages

```bash
pip install pandas openpyxl matplotlib numpy streamlit
```

---

## How to Run

### 1. Generate the charts

```bash
python graph.py
```

This reads the Excel survey data and saves three visualisation PNGs into the `charts/` folder.

### 2. Launch the interactive predictor

```bash
python -m streamlit run app.py
```

A browser tab will open with the full interactive app where you can select lifestyle factors and get a real-time Naive Bayes prediction.

---

## Data Exploration

### Raw Survey Counts

The survey data is first broken down by factor, comparing how many respondents fell into each category for Healthy vs Unhealthy outcomes.

![Lifestyle Evaluation — Raw Counts](charts/lifestyle_evaluation_chart.png)

**Figure 1:** Raw count distribution of each lifestyle factor, split by health outcome. The pie chart shows the overall class balance (55.6% Healthy, 44.4% Unhealthy).

---

## Data Preparation

### Conditional Probabilities — P(Feature | Result)

From the raw counts, conditional probabilities are calculated for every sub-factor given each outcome class.

![Data Preparation — Conditional Probabilities](charts/data_preparation_chart.png)

**Figure 2:** Conditional probability of each feature value given the outcome. The bottom-right panel shows the prior probabilities P(Healthy) = 10/18 ≈ 0.556 and P(Unhealthy) = 8/18 ≈ 0.444.

---

## How the Model Works

### Phase 1 — Learning (Training)

The model examines the spreadsheet and memorises historical odds:

1. **Prior Probability:** Out of all records, what fraction were Healthy vs Unhealthy?
2. **Likelihood Table:** For each factor value, what fraction of Healthy (and Unhealthy) records had that value?

That's the entire training process — just memorising historical frequencies.

### Phase 2 — Prediction (Inference)

Given a new set of inputs, the model:

1. Grabs the likelihood of each selected factor value for the **Healthy** class and multiplies them together with the Healthy prior:

```
P(Healthy) × P(Exercise=X | Healthy) × P(Diet=X | Healthy) × P(Sleep=X | Healthy) × ... = Healthy Score
```

2. Repeats the same multiplication for the **Unhealthy** class.

3. Normalises the two scores so they sum to 100% and picks the larger one.

### Naive Bayes Formula

$$P(y \mid X) = \frac{P(X \mid y) \cdot P(y)}{P(X)}$$

Where:
- **y** = class (Healthy or Unhealthy)
- **X** = observed feature values
- **P(X | y)** = product of individual feature likelihoods (the "naive" independence assumption)
- **P(y)** = prior probability of the class

---

## Prediction Example

### Test Input

| Factor | Value |
|---|---|
| Exercise | Sometimes |
| Diet | Junk Food |
| Sleep | Less |
| Stress Management | Struggling |
| Hydration | <8 glasses |

![Naive Bayes Classification — Problem & Solution](charts/naive_bayes_chart.png)

**Figure 3:** Full walkthrough of the prediction. The top chart compares likelihoods per factor. The bottom-left shows the normalised posterior: **5.4% Healthy vs 94.6% Unhealthy**. The model predicts **UNHEALTHY**.

---

## Interactive App Snapshot

The Streamlit app provides:

- **Dropdown selectors** for each of the five lifestyle factors
- **Real-time prediction** with colour-coded result banner
- **Full probability breakdown** — priors, likelihoods table, and normalised posteriors
- **Naive Bayes formula** display
- **All three charts** embedded below the prediction panel
- **Sidebar** showing the raw dataset and record counts

---

## Observations

- **Naive independence assumption:** The model treats each factor independently — it combines their probabilities but does not model interactions between factors (e.g., poor sleep *and* poor diet together may be worse than the sum of their parts).
- **Small dataset limitation:** With only 18 survey responses, some factor combinations have zero or near-zero counts. Laplace smoothing is applied in the interactive app to handle unseen combinations.
- **Deterministic intuition:** Despite the small sample, the model captures sensible patterns — unhealthy diets, poor sleep, and high stress all push the prediction toward Unhealthy.

---

## Authors

- **Rodnee Glen Martin**
- **Renier Apal**
- **Earl Lenser Bolansoy**

---

## License

This project is open-source and available under the [MIT License](LICENSE).
