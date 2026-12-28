# SMS Spam Detector

Paste in a text message and it tells you whether it looks like spam, and which words gave it away.
A beginner machine learning project in Python with scikit-learn and Streamlit.

![The app flagging a prize message as spam](screenshot.png)

## Run it

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python step1_explore.py        # look at the data
python step2_train.py          # train and test the model
python step3_predict.py "You won a free prize, call now"
streamlit run app.py           # open the web app
pytest                         # run the tests
```

## How it works

1. **Explore** (`step1_explore.py`): load 5,574 messages and remove 403 duplicates. Only 12.6% are spam.
2. **Train** (`step2_train.py`): turn each message into numbers with TF-IDF, then compare two models using cross-validation on the training data.
3. **Predict** (`step3_predict.py`): score a new message and show the words that pushed it towards spam.
4. **App** (`app.py`): the same thing in a web page.

## Results

| Model | F1 (5-fold cross-validation) |
|---|---|
| Naive Bayes | 0.750 |
| **Logistic Regression** | **0.916** |

Logistic Regression on 1,035 messages it had never seen:

- **Precision 89.6%**: 120 of the 134 messages it flagged really were spam.
- **Recall 91.6%**: it caught 120 of 131 spam messages.

Accuracy is left out on purpose. A model that always says "not spam" would score about 87% and catch nothing.

## Limitations

The messages are in English, mostly from the UK and Singapore, and from before 2012. The model knows
"claim your free prize" but has never seen UPI, KYC or WhatsApp scams. For example, it scores
"Your electricity will be disconnected tonight at 9.30 pm. Call our officer immediately" at 44%, so it misses it.

**Next step:** collect modern scam messages, add them to the training data, and measure whether it improves.

## Data

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Tiago Almeida and
José María Gómez Hidalgo, UCI Machine Learning Repository, CC BY 4.0.
