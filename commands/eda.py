
import click
from utils.data_handler import load_csv, validate_columns
from utils.visualization import plot_class_distribution


@click.group()
def eda():
    """Exploratory Data Analysis commands"""
    pass


@eda.command()
@click.option("--csv_path", required=True, help="Path to CSV file")
@click.option("--label_col", required=True, help="Label column name")
@click.option(
    "--plot_type",
    default="pie",
    type=click.Choice(["pie", "bar"]),
    help="Plot type",
)
def distribution(csv_path, label_col, plot_type):
    """Plot class distribution"""
    df = load_csv(csv_path)
    validate_columns(df, label_col=label_col)

    counts = df[label_col].value_counts()
    save_path = plot_class_distribution(counts, plot_type)

    click.echo(
        f"[EDA] Distribution | CSV: {csv_path} | Label: {label_col} | Plot: {plot_type}"
    )
    click.echo(f"[EDA] Saved to {save_path}")
