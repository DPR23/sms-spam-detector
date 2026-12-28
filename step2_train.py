"""Step 2: train two models, keep the better one, and test it honestly.

Run:  python step2_train.py
"""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from step1_explore import load_data, load_india_data
from text_cleaning import clean_text

MODEL_PATH = "model.joblib"


def build_models():
    """Each model is a pipeline: message -> clean words -> TF-IDF numbers -> classifier."""
    return {
        "Naive Bayes": make_pipeline(TfidfVectorizer(preprocessor=clean_text), MultinomialNB()),
        "Logistic Regression": make_pipeline(
            TfidfVectorizer(preprocessor=clean_text),
            # "balanced" makes the rarer kind of message count for more.
            # A small alpha lets single words like "debited" count strongly.
            # 0.01 gave the fewest mistakes in cross-validation; the default
            # (1.0) flagged far more genuine bank messages.
            LogisticRegression(alpha=0.01, class_weight="balanced", max_iter=1000),
        ),
    }


def split(df):
    """Hide 20% of the messages for the final test.

    stratify keeps the same share of spam in both parts.
    """
    return train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)


def is_spam(df):
    return (df["label"] == "spam").astype(int)  # 1 = spam, 0 = ham


def report(title, model, test):
    """Count what the model got right and wrong on messages it has never seen."""
    tn, fp, fn, tp = confusion_matrix(is_spam(test), model.predict(test["message"])).ravel()
    print(f"  {title:<32} spam caught {tp:>3}/{tp + fn:<3} ({tp / (tp + fn):.1%})   "
          f"genuine wrongly flagged {fp:>2}/{fp + tn}")


def main():
    # Split each dataset on its own, so we can score them separately.
    uk_train, uk_test = split(load_data())
    india_train, india_test = split(load_india_data())
    train = pd.concat([uk_train, india_train])

    # Choose a model using the training part only (5-fold cross-validation).
    # F1 combines precision and recall into one number; 1.0 is perfect.
    # shuffle=True because the two datasets sit one after the other.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print("Comparing models (F1 score, higher is better):")
    models = build_models()
    scores = {}
    for name, model in models.items():
        scores[name] = cross_val_score(
            model, train["message"], is_spam(train), cv=folds, scoring="f1"
        ).mean()
        print(f"  {name:<20} {scores[name]:.3f}")
    best_name = max(scores, key=scores.get)
    print(f"Winner: {best_name}\n")

    # Did the Indian messages help? Train the same model without and with them.
    before = build_models()[best_name].fit(uk_train["message"], is_spam(uk_train))
    after = models[best_name].fit(train["message"], is_spam(train))
    for title, model in [("BEFORE (no Indian messages)", before), ("AFTER (with Indian messages)", after)]:
        print(title)
        report("Indian test messages", model, india_test)
        report("Original test messages", model, uk_test)

    joblib.dump(after, MODEL_PATH)
    print(f"\nSaved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
