import pandas as pd
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import dagshub 
import json    
import joblib
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, 
                           recall_score, f1_score, confusion_matrix, 
                           roc_auc_score, classification_report)
from sklearn.utils import estimator_html_repr

def modell_tuningd():
    try:
        print("Initializing DagsHub connection...")
        dagshub.init(
            repo_owner='millkywaay', 
            repo_name='mlsystem-heart-disease', 
            mlflow=True
        )
        print("Successfully connected to DagsHub!")
    except Exception as e:
        print(f"Error connecting to DagsHub: {e}")
        print("Falling back to local MLflow tracking...")
        mlflow.set_tracking_uri("file:///tmp/mlruns")

    experiment_name = "Heart_Disease_SVC_Tuning"
    mlflow.set_experiment(experiment_name)
    
    try:
        print("Loading training and test data...")
        train_df = pd.read_csv('heart_disease_preprocessing/train_processed.csv')
        test_df = pd.read_csv('heart_disease_preprocessing/test_processed.csv')
        
        X_train = train_df.drop('target', axis=1)
        y_train = train_df['target']
        X_test = test_df.drop('target', axis=1)
        y_test = test_df['target']
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    param_grid = {
        'C': [0.1, 1, 10],
        'kernel': ['rbf', 'linear'],
        'gamma': ['scale', 'auto']
    }

    with mlflow.start_run(run_name="Optimized_SVC_Model"):
        print("\n=== Starting Model Training ===")
        
        mlflow.log_param("model_type", "SupportVectorClassifier")
        mlflow.log_param("param_grid", json.dumps(param_grid))
        
        print("Performing grid search...")
        svc = SVC(probability=True, random_state=42)
        grid_search = GridSearchCV(
            estimator=svc, 
            param_grid=param_grid, 
            cv=5, 
            scoring='accuracy', 
            n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_

        print("Best Params:", grid_search.best_params_)
        print("Types:", {k: type(v) for k, v in grid_search.best_params_.items()})
        
        mlflow.log_params({k: str(v) for k, v in grid_search.best_params_.items()})

        print(f"Best parameters found: {grid_search.best_params_}")

        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)
        
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc_score": roc_auc
        })
        print("\n=== Model Metrics ===")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")

        print("\nLogging model...")
        model_path = "svc_best_model.pkl"
        joblib.dump(best_model, model_path)
        mlflow.log_artifact(model_path, artifact_path="model")
                
        print("Generating confusion matrix...")
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Healthy', 'Disease'], 
                   yticklabels=['Healthy', 'Disease'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        cm_path = "confusion_matrix.png"
        plt.savefig(cm_path)
        plt.close()
        mlflow.log_artifact(cm_path, "evaluation_plots")
        
        print("Generating classification report...")
        report_dict = classification_report(y_test, y_pred, output_dict=True)
        report_path = "classification_report.json"
        with open(report_path, 'w') as f:
            json.dump(report_dict, f, indent=4)
        mlflow.log_artifact(report_path, "evaluation_metrics")

        print("Generating model documentation...")
        estimator_html = estimator_html_repr(best_model)
        html_path = "model_details.html"
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(estimator_html)
        mlflow.log_artifact(html_path, "documentation")

        mlflow.log_dict(
            {"features": list(X_train.columns)}, 
            "input_features.json"
        )

        print("\n=== Run Completed Successfully ===")
        print(f"View run at: {mlflow.get_artifact_uri()}")

if __name__ == '__main__':
    modell_tuningd()