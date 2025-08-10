import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn

def run_modeling():
    """
    Fungsi untuk melatih model Logistic Regression sederhana
    dan mencatatnya menggunakan MLflow autolog.
    """
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    
    experiment_name = "Heart_Disease_Prediction_Basic"
    mlflow.set_experiment(experiment_name)
    
    print(f"MLflow experiment '{experiment_name}' telah diatur.")
    train_df = pd.read_csv('heart_disease_preprocessing/train_processed.csv')

    X_train = train_df.drop('target', axis=1)
    y_train = train_df['target']
    
    with mlflow.start_run(run_name="LogisticRegression_Autolog"):
        mlflow.sklearn.autolog()
        
        print("Melatih model Logistic Regression...")
        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        accuracy = accuracy_score(y_train, y_pred_train)
        
        print(f"Model selesai dilatih.")
        print(f"Akurasi pada data latih: {accuracy:.4f}")
        print("Hasil dan artefak disimpan di MLflow.")

if __name__ == '__main__':
    run_modeling()