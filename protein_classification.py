#!/usr/bin/env python3
"""Protein Classification Comparison.

Can a protein's family be predicted from its amino-acid sequence alone?

This project benchmarks classical machine-learning classifiers on that
question using Protein Data Bank (PDB) data: protein sequences are turned
into character 4-gram features and classifiers learn to predict the
protein's family classification.

Dataset: "Protein Data Set" on Kaggle (PDB sequences + characteristics)
    https://www.kaggle.com/datasets/shahir/protein-data-set

Usage:
    python protein_classification.py --seq data_seq.csv --char data_char.csv

The two CSV files come from the Kaggle dataset above:
    --seq   the sequences file (columns include structureId, sequence,
            macromoleculeType)
    --char  the characteristics file (columns include structureId,
            classification, macromoleculeType)

Results on the full dataset (346,321 proteins; 44 families with more
than 1,000 records each; 80/20 train/test split):
    Multinomial Naive Bayes   accuracy 0.764
    AdaBoost                  accuracy 0.186
"""

import argparse

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.ensemble import AdaBoostClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


def load_data(seq_path, char_path):
    """Load the sequence and characteristics datasets."""
    df_seq = pd.read_csv(seq_path)
    df_char = pd.read_csv(char_path)
    print("Datasets have been loaded...")
    return df_seq, df_char


def build_dataset(df_seq, df_char):
    """Keep only proteins and join classification to sequence."""
    protein_char = df_char[df_char.macromoleculeType == "Protein"]
    protein_seq = df_seq[df_seq.macromoleculeType == "Protein"]

    protein_char = protein_char[["structureId", "classification"]]
    protein_seq = protein_seq[["structureId", "sequence"]]

    model_f = protein_char.set_index("structureId").join(
        protein_seq.set_index("structureId"), how="inner"
    )
    model_f = model_f.dropna()
    print(
        "%d is the number of proteins that have a classification and sequence"
        % model_f.shape[0]
    )
    return model_f


def filter_classes(model_f, min_count=1000):
    """Keep only family classifications with at least ``min_count`` records.

    Rare families do not give a model enough examples to learn from, so
    they are filtered out before training.
    """
    counts = model_f.classification.value_counts()
    types = np.asarray(counts[counts > min_count].index)
    data = model_f[model_f.classification.isin(types)]
    print(types)
    print("%d is the number of records in the final filtered dataset" % data.shape[0])
    return data, types


def plot_class_distribution(model_f):
    """Plot the distribution of family-type counts."""
    counts = model_f.classification.value_counts()
    plt.figure()
    sns.kdeplot(counts, color="purple")
    plt.title("Count Distribution for Family Types")
    plt.ylabel("% of records")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", required=True, help="Path to the sequences CSV")
    parser.add_argument("--char", required=True, help="Path to the characteristics CSV")
    parser.add_argument(
        "--min-count",
        type=int,
        default=1000,
        help="Minimum records per family to keep (default: 1000)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Show the family-count distribution and confusion-matrix plots",
    )
    args = parser.parse_args()

    df_seq, df_char = load_data(args.seq, args.char)
    model_f = build_dataset(df_seq, df_char)

    if args.plot:
        plot_class_distribution(model_f)

    data, types = filter_classes(model_f, min_count=args.min_count)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        data["sequence"], data["classification"], test_size=0.2, random_state=1
    )

    # Character-level 4-gram features over the sequences
    vect = CountVectorizer(analyzer="char_wb", ngram_range=(4, 4))
    vect.fit(X_train)
    X_train_df = vect.transform(X_train)
    X_test_df = vect.transform(X_test)
    print(vect.get_feature_names_out()[-20:])

    prediction = {}

    # Naive Bayes model
    model = MultinomialNB()
    model.fit(X_train_df, y_train)
    NB_pred = model.predict(X_test_df)
    prediction["MultinomialNB"] = accuracy_score(NB_pred, y_test)
    print("MultinomialNB accuracy:", prediction["MultinomialNB"])
    print(classification_report(y_test, NB_pred))

    # AdaBoost model
    model = AdaBoostClassifier()
    model.fit(X_train_df, y_train)
    ADA_pred = model.predict(X_test_df)
    prediction["Adaboost"] = accuracy_score(ADA_pred, y_test)
    print("Adaboost accuracy:", prediction["Adaboost"])

    if args.plot:
        conf_mat = confusion_matrix(y_test, NB_pred, labels=types)
        conf_mat = conf_mat.astype("float") / conf_mat.sum(axis=1)[:, np.newaxis]
        fig, ax = plt.subplots()
        fig.set_size_inches(13, 8)
        sns.heatmap(conf_mat, ax=ax)
        plt.show()

    return prediction


if __name__ == "__main__":
    main()
