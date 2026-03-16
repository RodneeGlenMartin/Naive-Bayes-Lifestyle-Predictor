"""
Generate all three Naive Bayes visualisation charts from the survey data.

Charts produced (saved to charts/):
  1. lifestyle_evaluation_chart.png  — Raw counts per factor
  2. data_preparation_chart.png      — Conditional probabilities P(Feature | Result)
  3. naive_bayes_chart.png           — Prediction walkthrough for a test input
"""

import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(BASE_DIR, 'Lifestyle Evaluation.xlsx')
CHART_DIR = os.path.join(BASE_DIR, 'charts')
os.makedirs(CHART_DIR, exist_ok=True)

GREEN = '#4CAF50'
RED = '#F44336'

# ── Load & clean data ──
df = pd.read_excel(XLSX, sheet_name='Data', header=None)
df = df.iloc[3:].reset_index(drop=True)
df.columns = ['ID', 'EXERCISE', 'DIET', 'SLEEP', 'STRESS MANAGEMENT', 'HYDRATION', 'RESULT']
df = df.drop(columns=['ID'])
df['EXERCISE'] = df['EXERCISE'].fillna('None')

SHORTEN = {
    'Effectively (hobbies, rest, etc.)': 'Effectively',
    'Sometimes struggling': 'Struggling',
    'Poorly / Overwhelmed': 'Overwhelmed',
    '8 or more glasses': '8+ glasses',
    'Less than 8 glasses': '<8 glasses',
    "I don't keep track": 'Not tracked',
}
df['STRESS MANAGEMENT'] = df['STRESS MANAGEMENT'].replace(SHORTEN)
df['HYDRATION'] = df['HYDRATION'].replace(SHORTEN)

FACTORS = ['EXERCISE', 'DIET', 'SLEEP', 'STRESS MANAGEMENT', 'HYDRATION']


def chart_raw_counts(df):
    """Chart 1 — Lifestyle Evaluation: Raw Counts."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Lifestyle Evaluation \u2014 Raw Counts',
                 fontsize=20, fontweight='bold', y=0.98)
    fig.subplots_adjust(hspace=0.4, wspace=0.35, top=0.90, bottom=0.08)

    for idx, factor in enumerate(FACTORS):
        ax = axes[idx // 3][idx % 3]
        categories = sorted(df[factor].unique())
        h_counts = [len(df[(df[factor] == c) & (df['RESULT'] == 'Healthy')]) for c in categories]
        u_counts = [len(df[(df[factor] == c) & (df['RESULT'] == 'Unhealthy')]) for c in categories]
        x = np.arange(len(categories))
        w = 0.35
        b1 = ax.bar(x - w/2, h_counts, w, label='Healthy', color=GREEN,
                     edgecolor='white', zorder=3)
        b2 = ax.bar(x + w/2, u_counts, w, label='Unhealthy', color=RED,
                     edgecolor='white', zorder=3)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., h + 0.1, str(int(h)),
                            ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax.set_xlabel(factor, fontsize=12, fontweight='bold')
        ax.set_ylabel('Count', fontsize=11)
        ax.set_xticks(x)
        ml = max(len(c) for c in categories)
        ax.set_xticklabels(categories, fontsize=9.5,
                           rotation=15 if ml >= 12 else 0,
                           ha='right' if ml >= 12 else 'center')
        ax.legend(fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_ylim(0, max(max(h_counts), max(u_counts)) + 1.5)

    ax_pie = axes[1][2]
    rc = df['RESULT'].value_counts()
    _, _, autotexts = ax_pie.pie(
        rc.values, labels=rc.index, autopct='%1.1f%%',
        colors=[GREEN, RED], startangle=90,
        textprops={'fontsize': 12},
        wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    for t in autotexts:
        t.set_fontweight('bold')
        t.set_fontsize(13)
    ax_pie.set_title('Overall Result Distribution',
                     fontsize=13, fontweight='bold', pad=12)

    path = os.path.join(CHART_DIR, 'lifestyle_evaluation_chart.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  -> {path}')


def chart_conditional_probs():
    """Chart 2 — Data Preparation: Conditional Probabilities P(Feature | Result)."""
    prob_data = {
        'EXERCISE': {
            'cats': ['None', 'Regular', 'Sometimes'],
            'p_h':  [1/10, 2/10, 7/10],
            'p_u':  [3/8,  0/8,  5/8],
            'frac_h': ['1/10', '2/10', '7/10'],
            'frac_u': ['3/8',  '0/8',  '5/8'],
        },
        'DIET': {
            'cats': ['Balanced', 'Junk Food'],
            'p_h':  [9/10, 1/10],
            'p_u':  [3/8,  5/8],
            'frac_h': ['9/10', '1/10'],
            'frac_u': ['3/8',  '5/8'],
        },
        'SLEEP': {
            'cats': ['Enough', 'Less'],
            'p_h':  [7/10, 3/10],
            'p_u':  [2/8,  6/8],
            'frac_h': ['7/10', '3/10'],
            'frac_u': ['2/8',  '6/8'],
        },
        'STRESS\nMANAGEMENT': {
            'cats': ['Effectively', 'Overwhelmed', 'Struggling'],
            'p_h':  [9/10, 0/10, 1/10],
            'p_u':  [1/8,  2/8,  5/8],
            'frac_h': ['9/10', '0/10', '1/10'],
            'frac_u': ['1/8',  '2/8',  '5/8'],
        },
        'HYDRATION': {
            'cats': ['8+ glasses', 'Not tracked', '<8 glasses'],
            'p_h':  [4/10, 1/10, 5/10],
            'p_u':  [1/8,  6/8,  1/8],
            'frac_h': ['4/10', '1/10', '5/10'],
            'frac_u': ['1/8',  '6/8',  '1/8'],
        },
    }

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Data Preparation \u2014 Conditional Probabilities  P(Feature | Result)',
                 fontsize=19, fontweight='bold', y=0.98)
    fig.subplots_adjust(hspace=0.45, wspace=0.35, top=0.90, bottom=0.08)

    for idx, (factor, d) in enumerate(prob_data.items()):
        ax = axes[idx // 3][idx % 3]
        cats = d['cats']
        x = np.arange(len(cats))
        w = 0.35
        b1 = ax.bar(x - w/2, d['p_h'], w, label='P(\u00b7 | Healthy)', color=GREEN,
                     edgecolor='white', zorder=3)
        b2 = ax.bar(x + w/2, d['p_u'], w, label='P(\u00b7 | Unhealthy)', color=RED,
                     edgecolor='white', zorder=3)
        for bars, fracs in [(b1, d['frac_h']), (b2, d['frac_u'])]:
            for bar, frac in zip(bars, fracs):
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., h + 0.01,
                        frac, ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax.set_xlabel(factor, fontsize=12, fontweight='bold')
        ax.set_ylabel('Probability', fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(cats, fontsize=9.5)
        ax.set_ylim(0, 1.15)
        ax.legend(fontsize=8.5)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    ax_prior = axes[1][2]
    prior_labels = ['P(Healthy)', 'P(Unhealthy)']
    prior_vals = [10/18, 8/18]
    prior_fracs = ['10/18', '8/18']
    bars = ax_prior.bar(prior_labels, prior_vals, color=[GREEN, RED],
                        edgecolor='white', width=0.5, zorder=3)
    for bar, frac, val in zip(bars, prior_fracs, prior_vals):
        ax_prior.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                      f'{frac}\n({val:.3f})', ha='center', va='bottom',
                      fontsize=11, fontweight='bold')
    ax_prior.set_title('Prior Probability  P(Result)',
                       fontsize=13, fontweight='bold', pad=12)
    ax_prior.set_ylabel('Probability', fontsize=11)
    ax_prior.set_ylim(0, 0.8)
    ax_prior.set_axisbelow(True)
    ax_prior.grid(axis='y', alpha=0.3)
    ax_prior.spines['top'].set_visible(False)
    ax_prior.spines['right'].set_visible(False)

    path = os.path.join(CHART_DIR, 'data_preparation_chart.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  -> {path}')


def chart_naive_bayes():
    """Chart 3 — Naive Bayes Classification: Problem & Solution."""
    fig = plt.figure(figsize=(18, 11))
    fig.suptitle('Naive Bayes Classification \u2014 Problem & Solution',
                 fontsize=20, fontweight='bold', y=0.97)

    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3,
                          top=0.90, bottom=0.06, left=0.06, right=0.96)

    features = ['EXERCISE\n= Sometimes', 'DIET\n= Junk Food', 'SLEEP\n= Less',
                'STRESS MGMT\n= Struggling', 'HYDRATION\n= <8 glasses']
    p_given_h = [0.7, 0.1, 0.3, 0.1, 0.5]
    p_given_u = [0.625, 0.625, 0.75, 0.625, 0.125]
    frac_h = ['7/10', '1/10', '3/10', '1/10', '5/10']
    frac_u = ['5/8', '5/8', '6/8', '5/8', '1/8']

    ax_cond = fig.add_subplot(gs[0, :])
    x = np.arange(len(features))
    w = 0.35
    b1 = ax_cond.bar(x - w/2, p_given_h, w, label='P(Feature | Healthy)',
                     color=GREEN, edgecolor='white', zorder=3)
    b2 = ax_cond.bar(x + w/2, p_given_u, w, label='P(Feature | Unhealthy)',
                     color=RED, edgecolor='white', zorder=3)
    for bars, fracs in [(b1, frac_h), (b2, frac_u)]:
        for bar, frac in zip(bars, fracs):
            h = bar.get_height()
            ax_cond.text(bar.get_x() + bar.get_width()/2., h + 0.01,
                         frac, ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax_cond.set_ylabel('Probability', fontsize=12)
    ax_cond.set_xticks(x)
    ax_cond.set_xticklabels(features, fontsize=10)
    ax_cond.set_ylim(0, 1.0)
    ax_cond.legend(fontsize=11, loc='upper right')
    ax_cond.set_title('Likelihoods for Test Input',
                      fontsize=14, fontweight='bold', pad=10)
    ax_cond.set_axisbelow(True)
    ax_cond.grid(axis='y', alpha=0.3)
    ax_cond.spines['top'].set_visible(False)
    ax_cond.spines['right'].set_visible(False)

    ax_post = fig.add_subplot(gs[1, 0])
    post_labels = ['P(Healthy | X)', 'P(Unhealthy | X)']
    post_vals = [0.0005833333333333334, 0.010172526041666664]
    total = sum(post_vals)
    post_pct = [v / total * 100 for v in post_vals]
    bars = ax_post.bar(post_labels, post_pct, color=[GREEN, RED],
                       edgecolor='white', width=0.5, zorder=3)
    for bar, pct, raw in zip(bars, post_pct, post_vals):
        ax_post.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                     f'{pct:.1f}%\n({raw:.6f})', ha='center', va='bottom',
                     fontsize=11, fontweight='bold')
    ax_post.set_title('Posterior Probability (Normalized)',
                      fontsize=13, fontweight='bold', pad=10)
    ax_post.set_ylabel('Probability %', fontsize=11)
    ax_post.set_ylim(0, 110)
    ax_post.set_axisbelow(True)
    ax_post.grid(axis='y', alpha=0.3)
    ax_post.spines['top'].set_visible(False)
    ax_post.spines['right'].set_visible(False)

    ax_pred = fig.add_subplot(gs[1, 1])
    ax_pred.axis('off')
    ax_pred.text(0.5, 0.88, 'Naive Bayes Formula', fontsize=14, fontweight='bold',
                 ha='center', va='top', transform=ax_pred.transAxes)
    ax_pred.text(0.5, 0.76, r'$P(y \mid X) = \frac{P(X \mid y) \cdot P(y)}{P(X)}$',
                 fontsize=18, ha='center', va='top', transform=ax_pred.transAxes,
                 math_fontfamily='cm')
    ax_pred.text(0.5, 0.58, 'Test Input:', fontsize=12, fontweight='bold',
                 ha='center', va='top', transform=ax_pred.transAxes, color='#333')
    input_text = ('Exercise = Sometimes\nDiet = Junk Food\nSleep = Less\n'
                  'Stress Mgmt = Sometimes struggling\nHydration = Less than 8 glasses')
    ax_pred.text(0.5, 0.50, input_text, fontsize=10, ha='center', va='top',
                 transform=ax_pred.transAxes, color='#555', linespacing=1.5,
                 family='monospace')
    box = FancyBboxPatch((0.15, 0.02), 0.7, 0.16, transform=ax_pred.transAxes,
                         boxstyle='round,pad=0.02', facecolor=RED, alpha=0.15,
                         edgecolor=RED, linewidth=2)
    ax_pred.add_patch(box)
    ax_pred.text(0.5, 0.13, 'PREDICTION', fontsize=11, ha='center', va='center',
                 transform=ax_pred.transAxes, color='#555')
    ax_pred.text(0.5, 0.05, 'UNHEALTHY', fontsize=22, fontweight='bold',
                 ha='center', va='center', transform=ax_pred.transAxes, color=RED)

    path = os.path.join(CHART_DIR, 'naive_bayes_chart.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  -> {path}')


if __name__ == '__main__':
    print('Generating charts...')
    chart_raw_counts(df)
    chart_conditional_probs()
    chart_naive_bayes()
    print('Done — all charts saved to charts/')
