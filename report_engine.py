import csv
import io
import re
import textwrap
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import seaborn as sns

from eda_engine import plot_confusion_matrix, plot_feature_importance


def _clean_text(text):
    """Strip emoji characters that standard PDF fonts cannot render cleanly."""
    cleaned = re.sub(r'[^\x00-\x7F\u00B2\u2014\u2013]+', '', str(text))
    return re.sub(r'\s+', ' ', cleaned).strip()


def build_report_payload(filename, summary, insights, results):
    """Assemble a JSON-serializable summary of the complete AutoML experiment."""
    return {
        'filename': filename or 'dataset.csv',
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'dataset': {
            'rows': summary['rows'],
            'columns': summary['columns'],
            'duplicate_rows': summary['duplicate_rows'],
            'missing_values': summary['missing_values'],
            'insights': insights,
        },
        'target_column': results['target_column'],
        'problem_type': results['problem_type'],
        'preprocessing': results['preprocessing_info'],
        'best_model': results['best_model'],
        'leaderboard': results['leaderboard'],
        'feature_importance': results['feature_importance'],
        'confusion_matrix': results.get('confusion_matrix_data'),
        'model_report': results['model_report'],
    }


def generate_csv_report(report):
    """Serialize the AutoML experiment report into a structured CSV buffer."""
    text_buf = io.StringIO()
    writer = csv.writer(text_buf)

    best_entry = report['leaderboard'][0]
    suffix = '%' if report['problem_type'] == 'classification' else ''
    prep = report['preprocessing']
    ds = report['dataset']
    mr = report['model_report']

    writer.writerow(['Section', 'Field', 'Value', 'Extra'])
    writer.writerow(['Experiment Summary', 'Dataset', report['filename'], ''])
    writer.writerow(['Experiment Summary', 'Generated At', report['generated_at'], ''])
    writer.writerow(['Experiment Summary', 'Target Column', report['target_column'], ''])
    writer.writerow(['Experiment Summary', 'Problem Type', report['problem_type'].capitalize(), ''])
    writer.writerow(['Experiment Summary', 'Best Model', report['best_model'], ''])
    writer.writerow([
        'Experiment Summary',
        f"Best {best_entry['primary_metric']}",
        f"{best_entry['primary_score']}{suffix}",
        f"{best_entry['secondary_metric']}: {best_entry['secondary_score']}"
    ])
    writer.writerow(['Experiment Summary', f"Train {mr['metric_name']}", mr['train_score'], f"Test: {mr['test_score']}"])
    writer.writerow([])

    writer.writerow(['Dataset Summary', 'Rows', ds['rows'], ''])
    writer.writerow(['Dataset Summary', 'Columns', ds['columns'], ''])
    writer.writerow(['Dataset Summary', 'Duplicate Rows', ds['duplicate_rows'], ''])
    if ds['missing_values']:
        missing_str = '; '.join(f"{m['name']}: {m['count']} ({m['percent']}%)" for m in ds['missing_values'])
        writer.writerow(['Dataset Summary', 'Missing Values', missing_str, ''])
    else:
        writer.writerow(['Dataset Summary', 'Missing Values', 'None', ''])
    for idx, insight in enumerate(ds['insights'], start=1):
        writer.writerow(['Dataset Insights', f'Insight {idx}', _clean_text(insight), ''])
    writer.writerow([])

    writer.writerow(['Preprocessing', 'Train / Test Split', prep['split_ratio'], f"{prep['train_rows']} train / {prep['test_rows']} test"])
    writer.writerow(['Preprocessing', 'Numeric Features', ', '.join(prep['numeric_features']) or 'None', prep['numeric_steps']])
    writer.writerow(['Preprocessing', 'Categorical Features', ', '.join(prep['categorical_features']) or 'None', prep['categorical_steps']])
    writer.writerow(['Preprocessing', 'Target Encoding', prep['target_encoding'], ''])
    writer.writerow([])

    writer.writerow(['Model Leaderboard', 'Rank', 'Model', best_entry['primary_metric'], best_entry['secondary_metric']])
    for rank, model in enumerate(report['leaderboard'], start=1):
        writer.writerow([
            'Model Leaderboard',
            rank,
            model['name'],
            f"{model['primary_score']}{suffix}",
            model['secondary_score']
        ])
    writer.writerow([])

    if report['feature_importance']:
        writer.writerow(['Feature Importance', 'Rank', 'Feature', 'Relative Importance (%)'])
        for rank, item in enumerate(report['feature_importance'], start=1):
            writer.writerow(['Feature Importance', rank, item['feature'], item['importance']])
        writer.writerow([])

    cm_data = report.get('confusion_matrix')
    if cm_data:
        writer.writerow(['Confusion Matrix', 'Actual \\ Predicted'] + cm_data['labels'])
        for label, row in zip(cm_data['labels'], cm_data['matrix']):
            writer.writerow(['Confusion Matrix', label] + row)
        writer.writerow([])

    writer.writerow(['Model Report', 'Status', 'Finding', 'Detail', 'Recommendation'])
    for item in mr['items']:
        writer.writerow([
            'Model Report',
            item['status'].upper(),
            item['title'],
            item['detail'],
            item.get('recommendation') or ''
        ])

    byte_buf = io.BytesIO(text_buf.getvalue().encode('utf-8-sig'))
    byte_buf.seek(0)
    return byte_buf


def _draw_wrapped_lines(ax, x, y, text, width=92, fontsize=9, color='#334155', weight='normal', line_step=0.019):
    lines = textwrap.wrap(_clean_text(text), width=width) or ['']
    for line in lines:
        ax.text(x, y, line, fontsize=fontsize, color=color, fontweight=weight, va='top', transform=ax.transAxes)
        y -= line_step
    return y


def generate_pdf_report(report):
    """Render a multi-page AutoML experiment report PDF using Matplotlib PdfPages."""
    buf = io.BytesIO()
    best_entry = report['leaderboard'][0]
    suffix = '%' if report['problem_type'] == 'classification' else ''
    prep = report['preprocessing']
    ds = report['dataset']
    mr = report['model_report']

    with PdfPages(buf) as pdf:
        # Page 1: Summary, Insights, Preprocessing, Leaderboard, and Model Report
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0.06, 0.04, 0.88, 0.92])
        ax.axis('off')

        y = 0.98
        ax.text(0.0, y, 'AutoML Studio — Experiment Report', fontsize=17, fontweight='bold', color='#0f172a', va='top')
        y -= 0.032
        ax.text(
            0.0, y,
            f"Dataset: {report['filename']}   |   Generated: {report['generated_at']}",
            fontsize=9.5, color='#64748b', va='top'
        )
        y -= 0.025
        ax.plot([0, 1], [y, y], color='#cbd5e1', linewidth=1, transform=ax.transAxes)
        y -= 0.024

        # Key experiment overview
        ax.text(0.0, y, 'Experiment Overview', fontsize=11.5, fontweight='bold', color='#3c18c4', va='top')
        y -= 0.024
        overview_lines = [
            f"Target Column: {report['target_column']}   |   Problem Type: {report['problem_type'].capitalize()}",
            f"Best Model: {report['best_model']}   |   {best_entry['primary_metric']}: {best_entry['primary_score']}{suffix}   |   {best_entry['secondary_metric']}: {best_entry['secondary_score']}",
            f"Dataset Size: {ds['rows']} rows x {ds['columns']} columns   |   Duplicates: {ds['duplicate_rows']}   |   Train/Test: {prep['train_rows']} / {prep['test_rows']}"
        ]
        for line in overview_lines:
            y = _draw_wrapped_lines(ax, 0.01, y, line, width=96, fontsize=9.2, color='#1e293b')
        y -= 0.016

        # Dataset Insights
        ax.text(0.0, y, 'Dataset Insights', fontsize=11.5, fontweight='bold', color='#3c18c4', va='top')
        y -= 0.024
        for insight in ds['insights']:
            y = _draw_wrapped_lines(ax, 0.01, y, f"- {insight}", width=94, fontsize=9, color='#334155')
        y -= 0.016

        # Preprocessing
        ax.text(0.0, y, 'Preprocessing Pipeline', fontsize=11.5, fontweight='bold', color='#3c18c4', va='top')
        y -= 0.024
        num_cols = ', '.join(prep['numeric_features'][:10]) + ('...' if len(prep['numeric_features']) > 10 else '')
        cat_cols = ', '.join(prep['categorical_features'][:10]) + ('...' if len(prep['categorical_features']) > 10 else '')
        prep_lines = [
            f"Split Strategy: {prep['split_ratio']} ({prep['train_rows']} train, {prep['test_rows']} test)",
            f"Numeric ({len(prep['numeric_features'])}): {prep['numeric_steps']}" + (f" [{num_cols}]" if num_cols else ''),
            f"Categorical ({len(prep['categorical_features'])}): {prep['categorical_steps']}" + (f" [{cat_cols}]" if cat_cols else ''),
            f"Target Handling: {prep['target_encoding']}"
        ]
        for line in prep_lines:
            y = _draw_wrapped_lines(ax, 0.01, y, line, width=94, fontsize=8.8, color='#334155')
        y -= 0.018

        # Model Leaderboard Table
        ax.text(0.0, y, 'Model Leaderboard', fontsize=11.5, fontweight='bold', color='#3c18c4', va='top')
        y -= 0.014
        col_labels = ['Rank', 'Model', best_entry['primary_metric'], best_entry['secondary_metric']]
        table_rows = [
            [str(idx), m['name'], f"{m['primary_score']}{suffix}", str(m['secondary_score'])]
            for idx, m in enumerate(report['leaderboard'], start=1)
        ]
        table_height = 0.036 * (len(table_rows) + 1)
        tbl = ax.table(
            cellText=table_rows,
            colLabels=col_labels,
            loc='upper left',
            bbox=[0.0, max(0.05, y - table_height), 1.0, table_height],
            cellLoc='left'
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor('#e2e8f0')
            if r == 0:
                cell.set_facecolor('#f1f5f9')
                cell.set_text_props(weight='bold', color='#0f172a')
            elif r == 1:
                cell.set_facecolor('#f3f1ff')
                cell.set_text_props(weight='bold', color='#3c18c4')
            else:
                cell.set_facecolor('#ffffff')
                cell.set_text_props(color='#334155')

        y = y - table_height - 0.028

        # Automated Model Report
        ax.text(
            0.0, y,
            f"Automated Model Report (Train {mr['metric_name']}: {mr['train_score']} | Test {mr['metric_name']}: {mr['test_score']})",
            fontsize=11.5, fontweight='bold', color='#3c18c4', va='top'
        )
        y -= 0.026
        for item in mr['items']:
            if y < 0.06:
                break
            status_tag = '[WARNING]' if item['status'] == 'warning' else '[OK]'
            title_color = '#b45309' if item['status'] == 'warning' else '#047857'
            y = _draw_wrapped_lines(
                ax, 0.01, y, f"{status_tag} {item['title']}", width=92,
                fontsize=9.3, color=title_color, weight='bold'
            )
            y = _draw_wrapped_lines(ax, 0.025, y, item['detail'], width=90, fontsize=8.8, color='#334155')
            if item.get('recommendation'):
                y = _draw_wrapped_lines(
                    ax, 0.025, y, f"Recommendation: {item['recommendation']}", width=90,
                    fontsize=8.6, color='#78350f'
                )
            y -= 0.01

        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Feature Importance & Confusion Matrix Charts
        fi = report.get('feature_importance') or []
        cm_data = report.get('confusion_matrix')
        if fi or cm_data:
            fig2 = plt.figure(figsize=(8.27, 11.69))
            fig2.suptitle(
                f"Model Evaluation Visuals — {report['best_model']} ({report['target_column']})",
                fontsize=13, fontweight='bold', color='#0f172a', y=0.96
            )

            if fi and cm_data:
                sns.set_style('whitegrid')
                ax1 = fig2.add_axes([0.22, 0.54, 0.70, 0.35])
                plot_feature_importance(ax1, fi, report['best_model'])

                sns.set_style('white')
                ax2 = fig2.add_axes([0.16, 0.08, 0.68, 0.36])
                plot_confusion_matrix(ax2, np.array(cm_data['matrix']), cm_data['labels'], report['best_model'])
            elif fi:
                sns.set_style('whitegrid')
                ax1 = fig2.add_axes([0.22, 0.35, 0.70, 0.50])
                plot_feature_importance(ax1, fi, report['best_model'])
            elif cm_data:
                sns.set_style('white')
                ax2 = fig2.add_axes([0.16, 0.25, 0.68, 0.55])
                plot_confusion_matrix(ax2, np.array(cm_data['matrix']), cm_data['labels'], report['best_model'])

            pdf.savefig(fig2)
            plt.close(fig2)

    buf.seek(0)
    return buf
