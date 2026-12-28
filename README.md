# SMS Spam Detector

**[Try the live app](https://sms-spam-detector-nreux9fcrytbru2qbqm5yq.streamlit.app/)** (if it is asleep, wake it up and give it a minute)

Paste in a text message and it answers **spam**, **normal** or **not sure**, and shows which words gave it away.
It knows modern Indian scams too: fake SBI/YONO and KYC alerts, SIM blocking, electricity disconnection and lottery wins.
A beginner machine learning project in Python with scikit-learn and Streamlit.

![The app flagging an electricity disconnection scam](screenshot.png)

## Run it

Needs Python 3.12 or newer.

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
2. **Clean** (`text_cleaning.py`): replace links, phone numbers, dates and amounts with plain words, so "call 98765..." and "call 91234..." count as the same thing.
3. **Train** (`step2_train.py`): turn each message into numbers with TF-IDF, then compare two models using cross-validation on the training data.
4. **Predict** (`step3_predict.py`): score a new message and show the words that pushed it towards spam.
5. **App** (`app.py`): the same thing in a web page. If there is no saved model, it trains one when it starts.

## Results

Logistic Regression beat Naive Bayes (F1 0.950 against 0.898 in 5-fold cross-validation).

The original data is from the UK and Singapore, from before 2012, so I added 1,576 newer messages: 837 Indian scams,
328 fake parcel and job scams from several countries, and 411 genuine Indian messages (bank alerts, OTPs, deliveries,
bills, tickets and KYC notices). This is the same model trained without and with them, tested on messages it had never
seen, and counting any score of 50% or more as spam:

| | Without added messages | With added messages |
|---|---|---|
| Indian scams caught | 123 of 165 (74.5%) | **163 of 165 (98.8%)** |
| Fake parcel and job scams caught | 56 of 69 (81.2%) | **68 of 69 (98.6%)** |
| Genuine Indian messages wrongly flagged | 51 of 82 | **10 of 82** |
| Original spam caught | 121 of 131 (92.4%) | 120 of 131 (91.6%) |
| Original normal messages wrongly flagged | 4 of 904 | 5 of 904 |

### Three answers instead of two

Many false alarms had middling scores, so the app says "not sure" between 30% and 90% and suggests checking the
company's official app. The limits were chosen with cross-validation on the training data. What a user sees:

| | Spam | Not sure | Normal |
|---|---|---|---|
| Indian scams (165) | 159 | 4 | 2 |
| Genuine Indian messages (82) | 6 | 10 | 66 |
| Hand-written scams (28) | 20 | 5 | 3 |
| Hand-written genuine messages (40) | 0 | 8 | 32 |

The hand-written messages are in `data/check_messages.csv` and are never used for training. Round 1 influenced which
kinds of messages I added, so round 2 was written afterwards, before retraining, as a fresh check.

### Keeping the test honest

- **Near-copies removed.** Scammers resend one template with tiny changes. 4,475 collected messages became 1,576, so the model is not tested on something it has practically seen.
- **No shortcuts.** The scam data hides details with tags like `<URL>`. A model could learn "`<URL>` means scam" and look brilliant while learning nothing. Real links and hidden links are turned into the same word.

## Limitations

- **Some genuine messages still worry it**, mostly ones with words scammers love, such as "KYC" or "documents". Most of these now get "not sure".
- **It misses some scams completely:** Hinglish lottery messages, fake traffic challan apps, and "Papa, this is my new number, send money".
- **Many genuine bank examples are anonymised or made up**, because few people publish their real bank messages.
- It is a learning project. Do not rely on it alone to decide whether a message is safe.

**Next step:** more genuine messages and Hinglish scams, with personal details removed.

## Data

- [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Tiago Almeida and José María Gómez Hidalgo, UCI Machine Learning Repository, CC BY 4.0.
- `data/india_sms.csv`, built by `build_india_data.py`. Phone numbers, links, emails and UPI IDs are hidden. Sources and licences are in [data/LICENSES.md](data/LICENSES.md).
