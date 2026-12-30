# Protein Classification Comparison

Can a protein's family be determined from its amino-acid sequence alone?

Established tools like BLAST answer that question with sequence alignment. This project explores the machine-learning alternative: it benchmarks classical classifiers that predict a protein's family classification using only its sequence, on Protein Data Bank (PDB) data.

## Results

Trained on 278,866 proteins across the 44 families with more than 1,000 records each (80/20 train/test split, character 4-gram features):

| Model | Test accuracy |
| --- | --- |
| Multinomial Naive Bayes | **0.764** |
| AdaBoost | 0.186 |

Naive Bayes, a natural fit for count-based sequence features, clearly outperforms AdaBoost on this task.

![Confusion matrix for the Naive Bayes model](https://github.com/IDrDomino/protein_classification_comparison/assets/154571800/dc6980ba-8bfe-4f8a-8ce5-10ecfeec2e2a)

## Dataset

The [Protein Data Set on Kaggle](https://www.kaggle.com/datasets/shahir/protein-data-set) (see [dataset.md](dataset.md)), built from the Protein Data Bank. It provides two files:

- a sequences file (`structureId`, `sequence`, `macromoleculeType`)
- a characteristics file (`structureId`, `classification`, `macromoleculeType`)

After joining on `structureId` and dropping incomplete records, the working dataset holds **346,321 proteins**. Family sizes are heavily skewed (4,468 distinct classifications, most with very few records), so families with 1,000 or fewer records are filtered out before modeling.

![Family type count distribution](https://github.com/IDrDomino/protein_classification_comparison/assets/154571800/f002a934-f68d-4354-b47e-12b0b23f2169)

## Installation

```bash
git clone https://github.com/IDrDomino/protein_classification_comparison.git
cd protein_classification_comparison
pip install -r requirements.txt
```

Requires Python 3 with pandas, numpy, matplotlib, seaborn, and scikit-learn.

## Usage

Download the dataset from Kaggle (link above), then run:

```bash
python protein_classification.py --seq path/to/data_seq.csv --char path/to/data_char.csv
```

Options:

- `--min-count N` — minimum records per family to keep (default: 1000)
- `--plot` — also show the family-count distribution and the confusion-matrix heatmap

## Method

1. Load both datasets and filter to proteins only (`macromoleculeType == "Protein"`).
2. Join classification to sequence on `structureId`; drop rows with missing values.
3. Keep the family classifications with more than 1,000 records (44 families, 278,866 records).
4. Split 80/20 into train and test sets.
5. Vectorize sequences with `CountVectorizer` using character-level 4-grams (`analyzer="char_wb"`, `ngram_range=(4, 4)`), so the models learn from short amino-acid motifs.
6. Train and compare Multinomial Naive Bayes and AdaBoost; evaluate with accuracy, a classification report, and a normalized confusion matrix.

## Repository structure

- `protein_classification.py` — the full pipeline as a runnable script
- `dataset.md` — dataset source and download link
- `requirements.txt` — Python dependencies

## Author

Antonio Domino — M.S. Human Genetics and Genomics. More bioinformatics projects: [github.com/IDrDomino](https://github.com/IDrDomino)

## License

MIT — see [LICENSE](LICENSE).
