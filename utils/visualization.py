import os
import matplotlib.pyplot as plt


def plot_class_distribution(counts, plot_type="pie", output_path="outputs/visualizations"):
    os.makedirs(output_path, exist_ok=True)

    plt.figure(figsize=(6, 6))

    if plot_type == "bar":
        counts.plot(kind="bar")
        plt.ylabel("Count")
        plt.xlabel("Class")
    else:
        counts.plot(kind="pie", autopct="%1.1f%%")
        plt.ylabel("")

    plt.title("Class Distribution")

    save_path = os.path.join(output_path, "class_distribution.png")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    return save_path
