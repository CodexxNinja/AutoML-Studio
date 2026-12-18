import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_absolute_error, confusion_matrix
from eda_engine import generate_feature_importance_chart, generate_confusion_matrix_chart
import joblib
import os


def detect_problem_type(y):
    """Decide if this is classification or regression based on the target column."""
    if pd.api.types.is_string_dtype(y) or y.dtype == 'object' or y.dtype.name == 'category':
        return 'classification'

    unique_ratio = y.nunique() / len(y)
    # Few unique values relative to dataset size AND they look like whole numbers -> likely classification
    if y.nunique() <= 15 and unique_ratio < 0.05:
        return 'classification'

    return 'regression'


def build_preprocessor(X):
    """Build a preprocessing pipeline that handles missing values, scaling, and encoding automatically."""
    numeric_features = X.select_dtypes(include=['number']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

    return preprocessor


def get_candidate_models(problem_type):
    """Return a dict of model name -> untrained model instance to try."""
    if problem_type == 'classification':
        return {
            'Logistic Regression': LogisticRegression(max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42)
        }
    else:
        return {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Decision Tree': DecisionTreeRegressor(random_state=42)
        }


def calculate_feature_importance(pipeline):
    """Extract normalized, column-level feature importance scores sorted descending."""
    preprocessor = pipeline.named_steps['preprocessor']
    model = pipeline.named_steps['model']

    if hasattr(model, 'feature_importances_'):
        raw_weights = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, 'coef_'):
        coef = np.asarray(model.coef_, dtype=float)
        raw_weights = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        return []

    column_scores = {}
    idx = 0

    for name, transformer, cols in preprocessor.transformers_:
        if not cols or transformer == 'drop':
            continue

        if name == 'num':
            for col in cols:
                if idx < len(raw_weights):
                    column_scores[col] = float(raw_weights[idx])
                    idx += 1
        elif name == 'cat':
            onehot = transformer.named_steps['onehot']
            for col, categories in zip(cols, onehot.categories_):
                n_cats = len(categories)
                column_scores[col] = float(np.sum(raw_weights[idx:idx + n_cats]))
                idx += n_cats

    total = sum(column_scores.values())
    if total <= 0:
        return [{'feature': col, 'importance': 0.0} for col in column_scores]

    ranked = [
        {'feature': col, 'importance': round((score / total) * 100, 1)}
        for col, score in column_scores.items()
    ]
    return sorted(ranked, key=lambda x: x['importance'], reverse=True)


def generate_model_report(best_pipeline, X_train, y_train, X_test, y_test, y_full, problem_type, label_map=None):
    """Analyze train/test generalization and class balance to surface warnings and recommendations."""
    train_preds = best_pipeline.predict(X_train)
    test_preds = best_pipeline.predict(X_test)
    items = []

    if problem_type == 'classification':
        metric_name = 'Accuracy'
        train_score = accuracy_score(y_train, train_preds)
        test_score = accuracy_score(y_test, test_preds)
        train_display = f'{round(train_score * 100, 1)}%'
        test_display = f'{round(test_score * 100, 1)}%'
        gap = train_score - test_score
        gap_display = f'{round(gap * 100, 1)}%'
        is_overfitting = gap > 0.10 or (train_score >= 0.98 and gap >= 0.07)
        is_underfitting = train_score < 0.65 and test_score < 0.65
    else:
        metric_name = 'R² Score'
        train_score = r2_score(y_train, train_preds)
        test_score = r2_score(y_test, test_preds)
        train_display = f'{round(train_score, 3)}'
        test_display = f'{round(test_score, 3)}'
        gap = train_score - test_score
        gap_display = f'{round(gap, 3)}'
        is_overfitting = gap > 0.10 or (train_score >= 0.95 and gap >= 0.08) or (test_score < 0 and train_score > 0.5)
        is_underfitting = train_score < 0.40 and test_score < 0.40

    if is_overfitting:
        items.append({
            'status': 'warning',
            'title': 'Possible Overfitting Detected',
            'detail': f'Train {metric_name} ({train_display}) is notably higher than test {metric_name} ({test_display}), a gap of {gap_display}.',
            'recommendation': 'Try applying regularization, limiting model complexity or tree depth, or collecting more training data.'
        })
    elif is_underfitting:
        items.append({
            'status': 'warning',
            'title': 'Possible Underfitting Detected',
            'detail': f'Both train {metric_name} ({train_display}) and test {metric_name} ({test_display}) are relatively low.',
            'recommendation': 'Try engineering stronger features, removing noisy columns, or collecting additional training data.'
        })
    else:
        items.append({
            'status': 'ok',
            'title': 'No Overfitting Detected',
            'detail': f'Train {metric_name} ({train_display}) and test {metric_name} ({test_display}) are well aligned.',
            'recommendation': None
        })

    if problem_type == 'classification':
        counts = y_full.value_counts()
        if len(counts) >= 2:
            reverse_map = {v: k for k, v in label_map.items()} if label_map else {}
            majority_cls = reverse_map.get(counts.index[0], counts.index[0])
            minority_cls = reverse_map.get(counts.index[-1], counts.index[-1])
            majority_cnt = int(counts.iloc[0])
            minority_cnt = int(counts.iloc[-1])
            total = int(counts.sum())
            majority_pct = round((majority_cnt / total) * 100, 1)
            minority_pct = round((minority_cnt / total) * 100, 1)
            ratio = round(majority_cnt / minority_cnt, 1) if minority_cnt > 0 else float('inf')

            if ratio >= 2.5 or minority_pct < 20.0:
                items.append({
                    'status': 'warning',
                    'title': 'Class Imbalance Detected',
                    'detail': f"'{minority_cls}' has {minority_cnt} records ({minority_pct}%) vs. '{majority_cls}' with {majority_cnt} records ({majority_pct}%) — a {ratio}x imbalance.",
                    'recommendation': 'Consider applying class balancing techniques (SMOTE/oversampling, undersampling, or balanced class weights), collecting more minority-class samples, and prioritizing F1 Score.'
                })
            else:
                items.append({
                    'status': 'ok',
                    'title': 'Balanced Class Distribution',
                    'detail': f"Target classes range from {minority_pct}% ('{minority_cls}') to {majority_pct}% ('{majority_cls}').",
                    'recommendation': None
                })

    if len(y_full) < 50:
        items.append({
            'status': 'warning',
            'title': 'Small Dataset Size',
            'detail': f'Only {len(y_full)} rows available ({len(y_train)} train / {len(y_test)} test), which can make scores volatile.',
            'recommendation': 'Collect more data if possible for more reliable model evaluation.'
        })

    return {
        'metric_name': metric_name,
        'train_score': train_display,
        'test_score': test_display,
        'warning_count': sum(1 for item in items if item['status'] == 'warning'),
        'items': items
    }


def train_and_evaluate(df, target_column, session_id, models_folder):
    """
    Main entry point: takes a dataframe + target column, trains multiple models,
    returns a leaderboard and saves the best model to disk.
    """
    df = df.dropna(subset=[target_column])  # can't use rows where the target itself is missing

    X = df.drop(columns=[target_column])
    y = df[target_column]

    problem_type = detect_problem_type(y)

    # Encode target for classification if it's text (e.g. "Yes"/"No")
    label_map = None
    if problem_type == 'classification' and (pd.api.types.is_string_dtype(y) or y.dtype == 'object' or y.dtype.name == 'category'):
        categories = sorted(y.unique().tolist())
        label_map = {cat: i for i, cat in enumerate(categories)}
        y = y.map(label_map).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor(X)
    candidates = get_candidate_models(problem_type)

    leaderboard = []
    trained_pipelines = {}
    trained_predictions = {}

    for name, model in candidates.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model)
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        if problem_type == 'classification':
            score = accuracy_score(y_test, predictions)
            f1 = f1_score(y_test, predictions, average='weighted')
            leaderboard.append({
                'name': name,
                'primary_metric': 'Accuracy',
                'primary_score': round(score * 100, 2),
                'secondary_metric': 'F1 Score',
                'secondary_score': round(f1, 3)
            })
        else:
            score = r2_score(y_test, predictions)
            mae = mean_absolute_error(y_test, predictions)
            leaderboard.append({
                'name': name,
                'primary_metric': 'R² Score',
                'primary_score': round(score, 3),
                'secondary_metric': 'MAE',
                'secondary_score': round(mae, 2)
            })

        trained_pipelines[name] = pipeline
        trained_predictions[name] = predictions

    # Rank by primary score, descending (higher is always better for both accuracy and R²)
    leaderboard.sort(key=lambda x: x['primary_score'], reverse=True)

    best_model_name = leaderboard[0]['name']
    best_pipeline = trained_pipelines[best_model_name]
    best_predictions = trained_predictions[best_model_name]

    feature_importance = calculate_feature_importance(best_pipeline)
    feature_importance_chart = generate_feature_importance_chart(feature_importance, best_model_name)
    model_report = generate_model_report(
        best_pipeline, X_train, y_train, X_test, y_test, y, problem_type, label_map
    )

    confusion_matrix_chart = None
    confusion_matrix_data = None
    if problem_type == 'classification':
        if label_map:
            reverse_map = {v: k for k, v in label_map.items()}
            label_indices = sorted(reverse_map.keys())
            class_labels = [str(reverse_map[i]) for i in label_indices]
        else:
            label_indices = sorted(np.unique(np.concatenate([y_test, best_predictions])).tolist())
            class_labels = [str(lbl) for lbl in label_indices]

        cm = confusion_matrix(y_test, best_predictions, labels=label_indices)
        confusion_matrix_chart = generate_confusion_matrix_chart(cm, class_labels, best_model_name)
        confusion_matrix_data = {'labels': class_labels, 'matrix': cm.tolist()}

    numeric_features = X.select_dtypes(include=['number']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
    preprocessing_info = {
        'train_rows': int(len(X_train)),
        'test_rows': int(len(X_test)),
        'split_ratio': '80% train / 20% test',
        'numeric_features': numeric_features,
        'categorical_features': categorical_features,
        'numeric_steps': 'Median imputation + Standard scaling' if numeric_features else 'None',
        'categorical_steps': 'Most-frequent imputation + One-hot encoding' if categorical_features else 'None',
        'target_encoding': 'Label encoded' if label_map else 'Native numeric'
    }

    # Save the winning pipeline to disk
    model_path = os.path.join(models_folder, f'{session_id}_model.joblib')
    joblib.dump({
        'pipeline': best_pipeline,
        'problem_type': problem_type,
        'label_map': label_map,
        'feature_columns': X.columns.tolist(),
        'target_column': target_column
    }, model_path)

    return {
        'problem_type': problem_type,
        'leaderboard': leaderboard,
        'best_model': best_model_name,
        'feature_columns': X.columns.tolist(),
        'target_column': target_column,
        'feature_importance': feature_importance,
        'feature_importance_chart': feature_importance_chart,
        'confusion_matrix_chart': confusion_matrix_chart,
        'confusion_matrix_data': confusion_matrix_data,
        'preprocessing_info': preprocessing_info,
        'model_report': model_report
    }