
from ml_engine import train_and_evaluate
from eda_engine import analyze_dataframe, generate_insights, detect_outliers, generate_eda_charts
from report_engine import build_report_payload, generate_csv_report, generate_pdf_report
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_file
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge
from dotenv import load_dotenv
import pandas as pd
import json
import os
import uuid
import tempfile

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY') or 'automl-studio-dev-key'

# Vercel serverless functions have a read-only filesystem.
# /tmp is writable, so store temporary uploads and generated files there.
TEMP_FOLDER = os.path.join(tempfile.gettempdir(), 'automl_studio')

app.config['UPLOAD_FOLDER'] = os.path.join(TEMP_FOLDER, 'uploads')
app.config['MODELS_FOLDER'] = os.path.join(TEMP_FOLDER, 'models')
app.config['MAX_CONTENT_LENGTH'] = 15 * 1024 * 1024  # 15MB

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODELS_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'csv'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_dataset_path(session_id):
    return os.path.join(app.config['UPLOAD_FOLDER'], f'{session_id}.csv')


def get_model_path(session_id):
    return os.path.join(app.config['MODELS_FOLDER'], f'{session_id}_model.joblib')


def get_report_path(session_id):
    return os.path.join(app.config['MODELS_FOLDER'], f'{session_id}_report.json')


def get_dataset_stem(filename):
    return os.path.splitext(secure_filename(filename or 'trained'))[0] or 'trained'


def get_model_download_name(filename):
    return f'{get_dataset_stem(filename)}_best_model.joblib'


def build_usage_snippet(df, feature_columns, model_filename, problem_type):
    sample_row = {}

    if not df.empty:
        first_valid = df[feature_columns].bfill().iloc[0]

        for col in feature_columns:
            val = first_valid[col]

            if pd.isna(val):
                sample_row[col] = 0
            elif hasattr(val, 'item'):
                sample_row[col] = val.item()
            else:
                sample_row[col] = val
    else:
        sample_row = {col: 0 for col in feature_columns}

    sample_lines = ',\n    '.join(
        f'{repr(k)}: {repr(v)}' for k, v in sample_row.items()
    )

    decode_block = (
        '\nlabel_map = bundle.get("label_map")\n'
        'if label_map:\n'
        '    reverse_map = {v: k for k, v in label_map.items()}\n'
        '    prediction = reverse_map.get(int(prediction), prediction)\n'
        if problem_type == 'classification'
        else ''
    )

    return (
        'import joblib\n'
        'import pandas as pd\n\n'
        f'bundle = joblib.load("{model_filename}")\n'
        'pipeline = bundle["pipeline"]\n\n'
        'sample = pd.DataFrame([{\n'
        f'    {sample_lines}\n'
        '}])\n\n'
        'prediction = pipeline.predict(sample)[0]'
        f'{decode_block}\n'
        'print("Prediction:", prediction)'
    )


def clear_experiment_session():
    for key in (
        'session_id',
        'filename',
        'target_column',
        'problem_type',
        'feature_columns'
    ):
        session.pop(key, None)


@app.route('/')
def home():
    return render_template('home.html')


@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':

        if 'file' not in request.files or request.files['file'].filename == '':
            flash('Please select a CSV file.', 'error')
            return redirect(url_for('upload'))

        file = request.files['file']

        if not allowed_file(file.filename):
            flash('Please upload a valid .csv file.', 'error')
            return redirect(url_for('upload'))

        try:
            clear_experiment_session()

            session_id = str(uuid.uuid4())[:8]
            filepath = get_dataset_path(session_id)

            file.save(filepath)

            df = pd.read_csv(filepath)

            if df.empty or df.shape[1] < 2:
                flash(
                    'Dataset must have at least 2 columns (features + target).',
                    'error'
                )
                os.remove(filepath)
                return redirect(url_for('upload'))

            session['session_id'] = session_id
            session['filename'] = secure_filename(file.filename)

            return redirect(url_for('configure'))

        except Exception as e:
            flash(f'Error reading file: {str(e)}', 'error')
            return redirect(url_for('upload'))

    clear_experiment_session()
    return render_template('upload.html')


@app.route('/configure')
def configure():
    session_id = session.get('session_id')

    if not session_id:
        flash('Please upload a dataset first.', 'error')
        return redirect(url_for('upload'))

    filepath = get_dataset_path(session_id)

    if not os.path.exists(filepath):
        flash('Your session expired. Please upload again.', 'error')
        return redirect(url_for('upload'))

    df = pd.read_csv(filepath)

    columns_info = []

    for col in df.columns:
        columns_info.append({
            'name': col,
            'dtype': str(df[col].dtype),
            'unique_values': int(df[col].nunique()),
            'missing': int(df[col].isnull().sum())
        })

    summary = analyze_dataframe(df)
    insights = generate_insights(df, summary)
    outliers = detect_outliers(df)
    charts = generate_eda_charts(df)

    return render_template(
        'configure.html',
        filename=session.get('filename'),
        columns=columns_info,
        rows=df.shape[0],
        summary=summary,
        insights=insights,
        outliers=outliers,
        charts=charts
    )


@app.route('/train', methods=['POST'])
def train():
    session_id = session.get('session_id')

    if not session_id:
        flash('Please upload a dataset first.', 'error')
        return redirect(url_for('upload'))

    target_column = request.form.get('target_column')

    if not target_column:
        flash('Please select a target column.', 'error')
        return redirect(url_for('configure'))

    filepath = get_dataset_path(session_id)

    if not os.path.exists(filepath):
        flash('Your session expired. Please upload again.', 'error')
        return redirect(url_for('upload'))

    df = pd.read_csv(filepath)

    if target_column not in df.columns:
        flash('Invalid target column selected.', 'error')
        return redirect(url_for('configure'))

    try:
        results = train_and_evaluate(
            df,
            target_column,
            session_id,
            app.config['MODELS_FOLDER']
        )

        session['problem_type'] = results['problem_type']
        session['feature_columns'] = results['feature_columns']
        session['target_column'] = results['target_column']

        summary = analyze_dataframe(df)
        insights = generate_insights(df, summary)

        report_payload = build_report_payload(
            session.get('filename'),
            summary,
            insights,
            results
        )

        with open(get_report_path(session_id), 'w', encoding='utf-8') as f:
            json.dump(report_payload, f)

        model_filename = get_model_download_name(session.get('filename'))

        usage_snippet = build_usage_snippet(
            df,
            results['feature_columns'],
            model_filename,
            results['problem_type']
        )

        return render_template(
            'results.html',
            **results,
            filename=session.get('filename'),
            model_filename=model_filename,
            usage_snippet=usage_snippet
        )

    except Exception as e:
        flash(f'Training failed: {str(e)}', 'error')
        return redirect(url_for('configure'))


@app.route('/download-model')
def download_model():
    session_id = session.get('session_id')

    if not session_id:
        flash('Please upload a dataset and train a model first.', 'error')
        return redirect(url_for('upload'))

    model_path = get_model_path(session_id)

    if not os.path.exists(model_path):
        flash('No trained model found. Please train a model first.', 'error')
        return redirect(url_for('configure'))

    download_name = get_model_download_name(session.get('filename'))

    return send_file(
        model_path,
        as_attachment=True,
        download_name=download_name
    )


@app.route('/download-report/<fmt>')
def download_report(fmt):
    session_id = session.get('session_id')

    if not session_id:
        flash('Please upload a dataset and train a model first.', 'error')
        return redirect(url_for('upload'))

    report_path = get_report_path(session_id)

    if not os.path.exists(report_path):
        flash('No experiment report found. Please train a model first.', 'error')
        return redirect(url_for('configure'))

    fmt = fmt.lower()

    if fmt not in ('pdf', 'csv'):
        flash('Unsupported report format. Choose PDF or CSV.', 'error')
        return redirect(url_for('configure'))

    with open(report_path, 'r', encoding='utf-8') as f:
        report_data = json.load(f)

    stem = get_dataset_stem(session.get('filename'))

    if fmt == 'pdf':
        buf = generate_pdf_report(report_data)

        return send_file(
            buf,
            as_attachment=True,
            download_name=f'{stem}_automl_report.pdf',
            mimetype='application/pdf'
        )

    buf = generate_csv_report(report_data)

    return send_file(
        buf,
        as_attachment=True,
        download_name=f'{stem}_automl_report.csv',
        mimetype='text/csv'
    )


@app.errorhandler(RequestEntityTooLarge)
@app.errorhandler(413)
def handle_file_too_large(_err):
    clear_experiment_session()

    max_mb = app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)

    flash(
        f'File is too large. Please upload a CSV file smaller than {max_mb} MB.',
        'error'
    )

    return render_template('upload.html'), 413


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
