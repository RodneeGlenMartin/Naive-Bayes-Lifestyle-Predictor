"""
Streamlit interactive Naive Bayes Lifestyle Health Predictor.

Run with:
    python -m streamlit run app.py
"""

import os
import math
import streamlit as st
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(BASE_DIR, 'Lifestyle Evaluation.xlsx')
CHART_DIR = os.path.join(BASE_DIR, 'charts')

SHORTEN = {
    'Effectively (hobbies, rest, etc.)': 'Effectively',
    'Sometimes struggling': 'Struggling',
    'Poorly / Overwhelmed': 'Overwhelmed',
    '8 or more glasses': '8+ glasses',
    'Less than 8 glasses': '<8 glasses',
    "I don't keep track": 'Not tracked',
}

FACTOR_OPTIONS = {
    'EXERCISE':          ['None', 'Regular', 'Sometimes'],
    'DIET':              ['Balanced', 'Junk Food'],
    'SLEEP':             ['Enough', 'Less'],
    'STRESS MANAGEMENT': ['Effectively', 'Overwhelmed', 'Struggling'],
    'HYDRATION':         ['8+ glasses', '<8 glasses', 'Not tracked'],
}


@st.cache_data
def load_data():
    df = pd.read_excel(XLSX, sheet_name='Data', header=None)
    df = df.iloc[3:].reset_index(drop=True)
    df.columns = ['ID', 'EXERCISE', 'DIET', 'SLEEP',
                   'STRESS MANAGEMENT', 'HYDRATION', 'RESULT']
    df = df.drop(columns=['ID'])
    df['EXERCISE'] = df['EXERCISE'].fillna('None')
    df['STRESS MANAGEMENT'] = df['STRESS MANAGEMENT'].replace(SHORTEN)
    df['HYDRATION'] = df['HYDRATION'].replace(SHORTEN)
    return df


def naive_bayes_predict(df, inputs: dict):
    """
    Manual Naive Bayes using Laplace smoothing.

    Returns dict with prior, likelihoods, posteriors, and prediction.
    """
    factors = list(inputs.keys())
    classes = ['Healthy', 'Unhealthy']
    n_total = len(df)

    priors = {}
    likelihoods = {c: {} for c in classes}
    for c in classes:
        subset = df[df['RESULT'] == c]
        priors[c] = len(subset) / n_total
        for f in factors:
            n_class = len(subset)
            n_feature = len(subset[subset[f] == inputs[f]])
            n_categories = df[f].nunique()
            likelihoods[c][f] = (n_feature + 1) / (n_class + n_categories)

    posteriors_raw = {}
    for c in classes:
        log_prob = math.log(priors[c])
        for f in factors:
            log_prob += math.log(likelihoods[c][f])
        posteriors_raw[c] = math.exp(log_prob)

    total = sum(posteriors_raw.values())
    posteriors_norm = {c: v / total for c, v in posteriors_raw.items()}
    prediction = max(posteriors_norm, key=posteriors_norm.get)

    return {
        'priors': priors,
        'likelihoods': likelihoods,
        'posteriors_raw': posteriors_raw,
        'posteriors_norm': posteriors_norm,
        'prediction': prediction,
    }


def main():
    st.set_page_config(page_title='Lifestyle Health Predictor',
                       page_icon='\U0001f9ec', layout='wide')
    st.title('\U0001f9ec Naive Bayes Lifestyle Health Predictor')
    st.markdown('Predict whether a person\'s lifestyle is **Healthy** or '
                '**Unhealthy** based on five factors, using a from-scratch '
                'Naive Bayes classifier trained on survey data.')

    df = load_data()

    # ── Sidebar: dataset info ──
    with st.sidebar:
        st.header('\U0001f4ca Dataset Overview')
        st.metric('Total Records', len(df))
        col1, col2 = st.columns(2)
        n_healthy = len(df[df['RESULT'] == 'Healthy'])
        n_unhealthy = len(df[df['RESULT'] == 'Unhealthy'])
        col1.metric('Healthy', n_healthy)
        col2.metric('Unhealthy', n_unhealthy)
        st.divider()
        st.subheader('Raw Survey Data')
        st.dataframe(df, use_container_width=True, height=300)

    # ── Main: input form ──
    st.subheader('\U0001f50d Enter Lifestyle Factors')
    cols = st.columns(5)
    inputs = {}
    for i, (factor, options) in enumerate(FACTOR_OPTIONS.items()):
        with cols[i]:
            inputs[factor] = st.selectbox(factor.title(), options, key=factor)

    if st.button('\U0001f52e Predict', type='primary', use_container_width=True):
        result = naive_bayes_predict(df, inputs)
        pred = result['prediction']
        colour = 'green' if pred == 'Healthy' else 'red'

        st.divider()

        # Prediction banner
        st.markdown(
            f'<div style="text-align:center; padding:1.5rem; '
            f'border-radius:12px; background:{colour}22; '
            f'border:2px solid {colour}">'
            f'<span style="font-size:1rem;color:#555">PREDICTION</span><br>'
            f'<span style="font-size:2.5rem;font-weight:800;color:{colour}">'
            f'{pred.upper()}</span></div>',
            unsafe_allow_html=True,
        )

        st.divider()

        # Breakdown
        left, right = st.columns(2)
        with left:
            st.subheader('Prior Probabilities — P(Result)')
            for c in ['Healthy', 'Unhealthy']:
                st.write(f'**P({c})** = {result["priors"][c]:.4f}')

            st.subheader('Likelihoods — P(Feature | Result)')
            rows = []
            for f in inputs:
                rows.append({
                    'Feature': f'{f} = {inputs[f]}',
                    'P(· | Healthy)': f'{result["likelihoods"]["Healthy"][f]:.4f}',
                    'P(· | Unhealthy)': f'{result["likelihoods"]["Unhealthy"][f]:.4f}',
                })
            st.table(pd.DataFrame(rows))

        with right:
            st.subheader('Posterior Probabilities')
            for c in ['Healthy', 'Unhealthy']:
                raw = result['posteriors_raw'][c]
                norm = result['posteriors_norm'][c]
                st.write(f'**P({c} | X)** = {raw:.10f}  →  '
                         f'**{norm*100:.1f}%** (normalized)')

            st.subheader('Naive Bayes Formula')
            st.latex(r'P(y \mid X) = \frac{P(X \mid y) \cdot P(y)}{P(X)}')

    # ── Charts section ──
    st.divider()
    st.header('\U0001f4c8 Visualisations')

    chart_files = [
        ('Lifestyle Evaluation — Raw Counts', 'lifestyle_evaluation_chart.png'),
        ('Data Preparation — Conditional Probabilities', 'data_preparation_chart.png'),
        ('Naive Bayes Classification — Problem & Solution', 'naive_bayes_chart.png'),
    ]
    for title, fname in chart_files:
        path = os.path.join(CHART_DIR, fname)
        if os.path.exists(path):
            st.subheader(title)
            st.image(path, use_container_width=True)
        else:
            st.info(f'Chart not found: `{fname}`. '
                    f'Run `python graph.py` first to generate charts.')


if __name__ == '__main__':
    main()
