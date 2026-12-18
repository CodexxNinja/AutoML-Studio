import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import io
import base64


def _fig_to_base64():
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close()
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    return f"data:image/png;base64,{encoded}"


def analyze_dataframe(df):
    summary = {
        'rows': df.shape[0],
        'columns': df.shape[1],
        'column_info': [],
        'missing_values': [],
        'duplicate_rows': int(df.duplicated().sum())
    }

    for col in df.columns:
        missing_count = int(df[col].isnull().sum())
        missing_pct = round((missing_count / len(df)) * 100, 1) if len(df) > 0 else 0

        summary['column_info'].append({
            'name': col,
            'dtype': str(df[col].dtype),
            'unique_values': int(df[col].nunique())
        })

        if missing_count > 0:
            summary['missing_values'].append({'name': col, 'count': missing_count, 'percent': missing_pct})

    return summary


def generate_insights(df, summary):
    insights = []
    numeric_df = df.select_dtypes(include='number')

    if summary['missing_values']:
        worst = max(summary['missing_values'], key=lambda x: x['percent'])
        insights.append(f"⚠️ '{worst['name']}' has the most missing data — {worst['percent']}% of its values are empty.")
    else:
        insights.append("✅ No missing values detected — this dataset is complete.")

    if summary['duplicate_rows'] > 0:
        pct = round((summary['duplicate_rows'] / summary['rows']) * 100, 1)
        insights.append(f"🔁 Found {summary['duplicate_rows']} duplicate rows ({pct}%) — consider removing them.")

    if numeric_df.shape[1] >= 2:
        corr = numeric_df.corr().abs()
        for col in corr.columns:
            corr.loc[col, col] = 0
        max_corr = corr.max().max()
        if max_corr > 0.01:
            col1, col2 = corr.stack().idxmax()
            strength = "very strongly" if max_corr > 0.8 else "strongly" if max_corr > 0.6 else "moderately"
            insights.append(f"🔗 '{col1}' and '{col2}' are {strength} correlated (score: {round(max_corr, 2)}).")

    return insights


def detect_outliers(df):
    numeric_df = df.select_dtypes(include='number')
    outlier_report = []

    for col in numeric_df.columns:
        data = numeric_df[col].dropna()
        if len(data) < 4:
            continue
        Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        outliers = data[(data < lower) | (data > upper)]
        if len(outliers) > 0:
            outlier_report.append({'column': col, 'count': len(outliers), 'percent': round((len(outliers) / len(data)) * 100, 1)})

    return sorted(outlier_report, key=lambda x: x['count'], reverse=True)


def plot_feature_importance(ax, feature_importances, model_name=None):
    """Draw a horizontal ranked feature importance bar chart onto an existing Axes."""
    top_items = feature_importances[:15]
    features = [item['feature'] for item in top_items]
    scores = [item['importance'] for item in top_items]

    colors = ['#3c18c4' if i == 0 else '#5b3df5' for i in range(len(top_items))]
    bars = ax.barh(features, scores, color=colors, height=0.62, edgecolor='none')
    ax.invert_yaxis()

    max_score = max(scores) if scores else 1
    ax.set_xlim(0, max_score * 1.18 if max_score > 0 else 1)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_width() + max_score * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f'{score:.1f}%',
            va='center',
            ha='left',
            fontsize=9,
            color='#334155',
            fontweight='bold' if score == max_score else 'normal'
        )

    title = f'Feature Importance ({model_name})' if model_name else 'Feature Importance'
    ax.set_title(title, fontsize=11, fontweight='bold', color='#0f172a', pad=10, loc='left')
    ax.set_xlabel('Relative Importance (%)', fontsize=9.5, color='#475569')
    ax.tick_params(axis='both', labelsize=9, colors='#334155')
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    sns.despine(ax=ax, top=True, right=True)


def generate_feature_importance_chart(feature_importances, model_name=None):
    if not feature_importances:
        return None

    sns.set_style('whitegrid')
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    plot_feature_importance(ax, feature_importances, model_name)
    plt.tight_layout()

    return _fig_to_base64()


def plot_confusion_matrix(ax, cm, class_labels, model_name=None):
    """Draw an annotated confusion matrix heatmap onto an existing Axes."""
    n_classes = len(class_labels)
    cmap = sns.light_palette('#4323d9', as_cmap=True)
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap=cmap,
        cbar=False,
        xticklabels=class_labels,
        yticklabels=class_labels,
        linewidths=0.8,
        linecolor='#e2e8f0',
        square=True,
        ax=ax
    )

    title = f'Confusion Matrix ({model_name})' if model_name else 'Confusion Matrix'
    ax.set_title(title, fontsize=11, fontweight='bold', color='#0f172a', pad=12, loc='left')
    ax.set_xlabel('Predicted Label', fontsize=9.5, color='#475569', labelpad=8)
    ax.set_ylabel('Actual Label', fontsize=9.5, color='#475569', labelpad=8)

    rotate_x = 30 if (n_classes > 4 or any(len(lbl) > 8 for lbl in class_labels)) else 0
    ax.tick_params(axis='x', rotation=rotate_x, labelsize=9, colors='#334155')
    ax.tick_params(axis='y', rotation=0, labelsize=9, colors='#334155')


def generate_confusion_matrix_chart(cm, class_labels, model_name=None):
    """Render an annotated confusion matrix heatmap for classification evaluation."""
    if cm is None or len(class_labels) == 0:
        return None

    sns.set_style('white')
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    plot_confusion_matrix(ax, cm, class_labels, model_name)
    plt.tight_layout()

    return _fig_to_base64()


def generate_eda_charts(df):
    chart_files = []
    numeric_cols = df.select_dtypes(include='number').columns.tolist()

    meaningful_cols = []
    for col in numeric_cols:
        if df[col].nunique() <= 1:
            continue
        unique_ratio = df[col].nunique() / len(df)
        if unique_ratio > 0.95 and df[col].nunique() > 50:
            continue
        meaningful_cols.append(col)

    meaningful_cols = sorted(meaningful_cols, key=lambda c: df[c].std() if df[c].std() == df[c].std() else 0, reverse=True)

    sns.set_style('whitegrid')

    if len(meaningful_cols) >= 2:
        plt.figure(figsize=(7, 5))
        corr = df[meaningful_cols].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
        plt.title('Correlation Heatmap')
        plt.tight_layout()
        chart_files.append({'title': 'Correlation Heatmap', 'image': _fig_to_base64()})

    for col in meaningful_cols[:3]:
        plt.figure(figsize=(5, 3.5))
        skew = df[col].skew()
        data = df[col].dropna()
        if abs(skew) > 2 and (data > 0).all():
            sns.histplot(data, kde=True, color='#4e22e6', log_scale=True)
            plt.title(f'{col} (log scale)')
        else:
            sns.histplot(data, kde=True, color='#4e22e6')
            plt.title(f'Distribution: {col}')
        plt.tight_layout()
        chart_files.append({'title': f'Distribution: {col}', 'image': _fig_to_base64()})

    return chart_files