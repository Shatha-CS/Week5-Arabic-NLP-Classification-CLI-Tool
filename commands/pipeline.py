
import click
import os
import subprocess


@click.command()
@click.option("--csv_path", required=True, help="Path to input CSV file")
@click.option("--text_col", required=True, help="Text column name")
@click.option("--label_col", required=True, help="Label column name")
def pipeline(csv_path, text_col, label_col):
    """
    Run full NLP pipeline: Preprocess → Embed → Train
    """

    click.echo(" Starting full NLP pipeline...")

    #  Preprocessing
    click.echo(" Step 1: Preprocessing text")
    subprocess.run([
        "python", "main.py", "preprocess", "clean",
        "--csv_path", csv_path,
        "--text_col", text_col
    ], check=True)

    processed_csv = "outputs/preprocessed.csv"

    # Embedding
    click.echo(" Step 2: TF-IDF embedding")
    subprocess.run([
        "python", "main.py", "embed", "tfidf",
        "--csv_path", processed_csv,
        "--text_col", text_col,
        "--output", "tfidf_vectors.pkl"
    ], check=True)

    embedding_path = "outputs/embeddings/tfidf_vectors.pkl"

    #  Training
    click.echo(" Step 3: Training models (LR, KNN, RF)")

    for model in ["logistic", "knn", "rf"]:
        subprocess.run([
            "python", "main.py", "train", model,
            "--csv_path", processed_csv,
            "--embedding_path", embedding_path,
            "--text_label", label_col
        ], check=True)

    click.echo(" Pipeline completed successfully!")
