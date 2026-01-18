# Arabic NLP Classification CLI Tool

## Project Summary

This project implements a **CLI tool** for Arabic text classification.  
It allows running a complete NLP workflow using command-line commands:

**EDA → Preprocessing → Embedding → Training**

The tool is designed so the instructor can easily test each step independently  
or run the entire pipeline in a single command.

---

## How to Run the Project (Instructor Guide)

All commands below are executed from the project root directory.

---

## 1️⃣ Exploratory Data Analysis (EDA)

```bash
python main.py eda distribution --csv_path outputs/preprocessed.csv --label_col class
```

### What this does

- Analyzes label distribution  
- Generates a pie chart of class balance  

### Output

- `outputs/visualizations/class_distribution.png`

---

## 2️⃣ Text Preprocessing

```bash
python main.py preprocess clean --csv_path outputs/preprocessed.csv --text_col description
```

### What this does

- Cleans Arabic text (normalization, noise removal)  
- Saves the cleaned text back to the CSV  

### Output

- Updated `outputs/preprocessed.csv`

---

## 3️⃣ Text Embedding (TF-IDF)

```bash
python main.py embed tfidf --csv_path outputs/preprocessed.csv --text_col description --output tfidf_vectors.pkl
```

### What this does

- Converts Arabic text into TF-IDF vectors  

### Output

- `outputs/embeddings/tfidf_vectors.pkl`

---

## 4️⃣ Model Training

All models use the same embeddings and dataset.

### Random Forest

```bash
python main.py train rf --csv_path outputs/preprocessed.csv --text_label class --embedding_path outputs/embeddings/tfidf_vectors.pkl
```

### K-Nearest Neighbors (KNN)

```bash
python main.py train knn --csv_path outputs/preprocessed.csv --text_label class --embedding_path outputs/embeddings/tfidf_vectors.pkl
```

### Logistic Regression

```bash
python main.py train logistic --csv_path outputs/preprocessed.csv --text_label class --embedding_path outputs/embeddings/tfidf_vectors.pkl
```

### What training does

- Trains the selected model  
- Evaluates accuracy  
- Saves a markdown report  

### Outputs

- `outputs/reports/rf_report.md`  
- `outputs/reports/knn_report.md`  
- `outputs/reports/logistic_report.md`

---

## ⭐ BONUS: One-Line Complete Pipeline

```bash
python main.py pipeline --csv_path outputs/preprocessed.csv --text_col description --label_col class
```

### What this does

- Runs preprocessing  
- Generates TF-IDF embeddings  
- Trains Logistic Regression, KNN, and Random Forest  
- Saves all outputs automatically  

---

## ✅ Bonus Features Implemented

- Multiple models implemented (Logistic Regression, KNN, Random Forest)
- Automatic report generation and saving (Markdown format)
- Arabic-specific text handling and preprocessing
- Hugging Face dataset usage during experimentation (code available and tested)
  

---

## Final Note

All commands above were tested successfully and produce valid outputs.  
The project is ready for evaluation.
