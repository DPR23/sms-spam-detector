"""Step 2: train two models, keep the better one, and test it honestly.

Run:  python step2_train.py
"""
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from step1_explore import load_data

MODEL_PATH = "model.joblib"


def build_models():
    """Each model is a pipeline: message -> TF-IDF numbers -> classifier."""
    return {
        "Naive Bayes": make_pipeline(TfidfVectorizer(), MultinomialNB()),
        "Logistic Regression": make_pipeline(
            TfidfVectorizer(),
            # "balanced" makes the rare spam messages count for more.
            LogisticRegression(class_weight="balanced", max_iter=1000),
        ),
    }


def main():
    df = load_data()
    X = df["message"]
    y = (df["label"] == "spam").astype(int)  # 1 = spam, 0 = ham

    # Hide 20% of the messages. They are used once, at the very end.
    # stratify=y keeps the same share of spam in both parts.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Choose a model using the training part only (5-fold cross-validation).
    # F1 combines precision and recall into one number; 1.0 is perfect.
    print("Comparing models (F1 score, higher is better):")
    models = build_models()
    scores = {}
    for name, model in models.items():
        scores[name] = cross_val_score(model, X_train, y_train, cv=5, scoring="f1").mean()
        print(f"  {name:<20} {scores[name]:.3f}")
    best_name = max(scores, key=scores.get)
    best = models[best_name].fit(X_train, y_train)

    # Now test the winner on the messages it has never seen.
    predicted = best.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
    print(f"\nWinner: {best_name}. Results on {len(X_test)} unseen messages:")
    print(f"  Precision {precision_score(y_test, predicted):.1%}  (of messages flagged as spam, how many really were)")
    print(f"  Recall    {recall_score(y_test, predicted):.1%}  (of all real spam, how much was caught)")
    print(f"  Spam caught: {tp}   Spam missed: {fn}")
    print(f"  Normal messages left alone: {tn}   Wrongly flagged: {fp}")

    joblib.dump(best, MODEL_PATH)
    print(f"\nSaved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
