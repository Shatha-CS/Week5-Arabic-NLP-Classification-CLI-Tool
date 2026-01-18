
import os
import click
from utils.data_handler import load_csv, validate_columns
from utils.arabic_text import preprocess_text


@click.group()
def preprocess():
    """Text preprocessing commands"""
    pass


@preprocess.command()
@click.option("--csv_path", required=True, help="Path to CSV file")
@click.option("--text_col", required=True, help="Text column name")
def clean(csv_path, text_col):
    """Clean Arabic text and save new CSV"""
    df = load_csv(csv_path)
    validate_columns(df, text_col=text_col)

    df[text_col] = df[text_col].apply(preprocess_text)

    os.makedirs("outputs", exist_ok=True)
    output_path = "outputs/preprocessed.csv"
    df.to_csv(output_path, index=False)

    click.echo(f"[Preprocess] Cleaned text saved to {output_path}")
