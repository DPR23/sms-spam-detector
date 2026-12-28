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

from step1_explore import load_check_messages, load_data, load_india_data
from text_cleaning import clean_text

MODEL_PATH = "model.joblib"

# In between these two, the honest answer is "not sure". Chosen with
# cross-validation: above 0.9 few genuine messages are flagged by mistake,
# and below 0.3 very few scams slip through.
SPAM_FROM = 0.9
NORMAL_BELOW = 0.3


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
    tn, fp, fn, tp = confusion_matrix(is_spam(test), model.predict(test["message"]), labels=[0, 1]).ravel()
    print(f"  {title:<28} spam caught {tp:>3}/{tp + fn:<3} ({tp / (tp + fn):.1%})   "
          f"genuine wrongly flagged {fp:>2}/{fp + tn}")


def train_final_model():
    """Train the chosen model on the training messages. Takes a few seconds."""
    train = pd.concat([split(load_data())[0], split(load_india_data())[0]])
    return build_models()["Logistic Regression"].fit(train["message"], is_spam(train))


def verdict(spam_probability):
    if spam_probability >= SPAM_FROM:
        return "spam"
    if spam_probability < NORMAL_BELOW:
        return "normal"
    return "not sure"


def report_verdicts(title, model, test):
    """Count what a person using the app would see."""
    said = pd.Series([verdict(p) for p in model.predict_proba(test["message"])[:, 1]], index=test.index)
    print(f"  {title}")
    for label, name in [("spam", "scams/spam"), ("ham", "genuine")]:
        counts = said[test["label"] == label].value_counts()
        if len(counts):
            print(f"    {name:<11} " + "   ".join(
                f"{answer}: {counts.get(answer, 0)}" for answer in ["spam", "not sure", "normal"]
            ))


def main():
    # Split each dataset on its own, so we can score them separately.
    uk_train, uk_test = split(load_data())
    india_train, india_test = split(load_india_data())
    train = pd.concat([uk_train, india_train])
    parcel_or_job = india_test["source"] == "smishing_imc25_world"
    check = load_check_messages()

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
        report("Indian test messages", model, india_test[~parcel_or_job])
        report("Parcel and job scams", model, india_test[parcel_or_job])
        report("Original test messages", model, uk_test)
        for number, messages in check.groupby("round"):
            report(f"Hand-written, round {number}", model, messages)

    print("\nWhat the app says (spam from 90%, normal below 30%, otherwise not sure)")
    report_verdicts("Indian test messages", after, india_test[~parcel_or_job])
    report_verdicts("Original test messages", after, uk_test)
    for number, messages in check.groupby("round"):
        report_verdicts(f"Hand-written, round {number}", after, messages)

    joblib.dump(after, MODEL_PATH)
    print(f"\nSaved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
