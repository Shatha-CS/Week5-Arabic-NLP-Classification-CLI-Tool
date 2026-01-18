
import click
import pickle
import os
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

@click.group()
def train():
    """Model training commands"""
    pass



#Logistic Regression
@train.command()
@click.option("--csv_path", required=True, help="Path to CSV with labels")
@click.option("--embedding_path", required=True, help="Path to embeddings .pkl file")
@click.option("--text_label", required=True, help="Label column name")
@click.option("--test_size", default=0.2, help="Test split size")
def logistic(csv_path, embedding_path, text_label, test_size):
    """Train Logistic Regression model"""

    #  Load labels
    df = pd.read_csv(csv_path)
    y = df[text_label]


    # Load embeddings
    with open(embedding_path, "rb") as f:
     embeddings = pickle.load(f)

    X = embeddings["vectors"]

        
    #  Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    #  Train model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    #  Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    #  Save report
    os.makedirs("outputs/reports", exist_ok=True)
    report_path = "outputs/reports/logistic_report.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Logistic Regression Training Report\n\n")
        f.write(f"- Accuracy: {acc:.4f}\n\n")
        f.write("## Classification Report\n")
        f.write("```\n")
        f.write(classification_report(y_test, y_pred))
        f.write("\n```")

    click.echo(f"[Train] Logistic Regression accuracy: {acc:.4f}")
    click.echo(f"[Train] Report saved to {report_path}")




#KNN
@train.command()
@click.option("--csv_path", required=True, help="Path to CSV with labels")
@click.option("--embedding_path", required=True, help="Path to embeddings .pkl file")
@click.option("--text_label", required=True, help="Label column name")
@click.option("--test_size", default=0.2, help="Test split size")
def knn(csv_path, embedding_path, text_label, test_size):
    """Train KNN model"""

    # Load data
    df = pd.read_csv(csv_path)
    y = df[text_label]

    # Load embeddings
    with open(embedding_path, "rb") as f:
        embeddings = pickle.load(f)

    X = embeddings["vectors"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # Train model
    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Save report
    os.makedirs("outputs/reports", exist_ok=True)
    report_path = "outputs/reports/knn_report.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# KNN Training Report\n\n")
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write("## Classification Report\n")
        f.write("```\n")
        f.write(classification_report(y_test, y_pred))
        f.write("\n```")

    click.echo(f"[Train] KNN accuracy: {acc:.4f}")
    click.echo(f"[Train] Report saved to {report_path}")





#Random Forest
@train.command()
@click.option("--csv_path", required=True, help="Path to CSV with labels")
@click.option("--embedding_path", required=True, help="Path to embeddings .pkl file")
@click.option("--text_label", required=True, help="Label column name")
@click.option("--test_size", default=0.2, help="Test split size")
def rf(csv_path, embedding_path, text_label, test_size):
    """Train Random Forest model"""

    # Load data
    df = pd.read_csv(csv_path)
    y = df[text_label]

    # Load embeddings
    with open(embedding_path, "rb") as f:
        embeddings = pickle.load(f)

    X = embeddings["vectors"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Save report
    os.makedirs("outputs/reports", exist_ok=True)
    report_path = "outputs/reports/rf_report.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Random Forest Training Report\n\n")
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write("## Classification Report\n")
        f.write("```\n")
        f.write(classification_report(y_test, y_pred))
        f.write("\n```")

    click.echo(f"[Train] Random Forest accuracy: {acc:.4f}")
    click.echo(f"[Train] Report saved to {report_path}")
