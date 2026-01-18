
from datasets import load_dataset
import pandas as pd


def load_csv(csv_path: str) -> pd.DataFrame:
    """
    Load a CSV file into a pandas DataFrame.

    Args:
        csv_path (str): Path to CSV file

    Returns:
        pd.DataFrame: Loaded dataframe
    """
    try:
        df = pd.read_csv(csv_path)
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"[ERROR] CSV file not found: {csv_path}")
    except Exception as e:
        raise RuntimeError(f"[ERROR] Failed to load CSV: {e}")


def validate_columns(
    df: pd.DataFrame,
    text_col: str | None = None,
    label_col: str | None = None,
):
    """
    Validate required columns exist in the dataframe.

    Args:
        df (pd.DataFrame): Loaded dataframe
        text_col (str): Name of text column
        label_col (str): Name of label column
    """
    columns = df.columns.tolist()

    if text_col and text_col not in columns:
        raise ValueError(
            f"[ERROR] Text column '{text_col}' not found. Available columns: {columns}"
        )

    if label_col and label_col not in columns:
        raise ValueError(
            f"[ERROR] Label column '{label_col}' not found. Available columns: {columns}"
        )







def load_hf_dataset(dataset_name: str, split: str = "train"):
    """
    Load a dataset from Hugging Face and return it as a pandas DataFrame.

    Args:
        dataset_name (str): Hugging Face dataset name (e.g. "ARBML/ArabicCorpus")
        split (str): Dataset split (train, test, validation)

    Returns:
        pd.DataFrame
    """
    print(f"[DataHandler] Loading Hugging Face dataset: {dataset_name} ({split})")

    dataset = load_dataset(dataset_name, split=split)
    df = dataset.to_pandas()

    print(f"[DataHandler] Loaded {len(df)} samples from Hugging Face")

    return df
