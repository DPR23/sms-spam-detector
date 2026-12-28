"""Step 3: use the trained model on your own message.

Run:  python step3_predict.py "You won a free prize, call now"
"""
import sys

import joblib

from step2_train import MODEL_PATH, verdict

# text_cleaning.py swaps details for these words; show them in plain English.
READABLE = {
    "weblink": "a link",
    "longnumber": "a phone or long number",
    "emailaddress": "an email or UPI ID",
    "datetime": "a date or time",
    "number": "a number",
}


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def predict(model, message):
    """Return the spam probability and the words that pushed it up.

    Logistic Regression gives every word a weight. Weight x TF-IDF value is
    how much that word pushed this message towards spam (+) or ham (-).
    """
    spam_probability = model.predict_proba([message])[0][1]

    vectorizer, classifier = model[0], model[-1]
    if not hasattr(classifier, "coef_"):  # Naive Bayes has no such weights
        return spam_probability, []
    row = vectorizer.transform([message])
    pushes = row.multiply(classifier.coef_[0]).tocoo()
    names = vectorizer.get_feature_names_out()
    words = [(names[col], push) for col, push in zip(pushes.col, pushes.data) if push > 0]
    words.sort(key=lambda pair: pair[1], reverse=True)
    return spam_probability, [(READABLE.get(word, word), push) for word, push in words[:5]]


def main():
    if len(sys.argv) < 2:
        sys.exit('Usage: python step3_predict.py "your message here"')
    probability, words = predict(load_model(), " ".join(sys.argv[1:]))
    print(f"{verdict(probability).upper()}  (spam score {probability:.0%})")
    if words and verdict(probability) != "normal":
        print("Words that looked spammy:", ", ".join(word for word, _ in words))


if __name__ == "__main__":
    main()
