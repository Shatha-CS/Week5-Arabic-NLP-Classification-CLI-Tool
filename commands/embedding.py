
import os
import pickle
import click
from sklearn.feature_extraction.text import TfidfVectorizer

from utils.data_handler import load_csv, validate_columns


@click.group()
def embed():
    """Text embedding commands"""
    pass


@embed.command()
@click.option("--csv_path", required=True, help="Path to CSV file")
@click.option("--text_col", required=True, help="Text column name")
@click.option("--max_features", default=5000, show_default=True, help="Max TF-IDF features")
@click.option("--output", required=True, help="Output pickle filename (e.g., tfidf_vectors.pkl)")
def tfidf(csv_path, text_col, max_features, output):
    """TF-IDF Embedding (sklearn)"""
    df = load_csv(csv_path)
    validate_columns(df, text_col=text_col)

    texts = df[text_col].astype(str).tolist()

    vectorizer = TfidfVectorizer(max_features=max_features)
    X = vectorizer.fit_transform(texts)

    os.makedirs("outputs/embeddings", exist_ok=True)
    out_path = os.path.join("outputs", "embeddings", output)

    payload = {
        "vectors": X,
        "vectorizer": vectorizer,
        "shape": X.shape,
    }

    with open(out_path, "wb") as f:
        pickle.dump(payload, f)

    click.echo(f"[Embed:TFIDF] Saved to {out_path} | Shape: {X.shape}")
