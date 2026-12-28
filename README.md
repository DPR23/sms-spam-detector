# SMS Spam Detector

Paste in a text message and it tells you whether it looks like spam, and which words gave it away.
It knows modern Indian scams too: fake SBI/YONO and KYC alerts, SIM blocking, electricity disconnection and lottery wins.
A beginner machine learning project in Python with scikit-learn and Streamlit.

![The app flagging an electricity disconnection scam](screenshot.png)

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
2. **Clean** (`text_cleaning.py`): replace links, phone numbers, dates and amounts with plain words, so "call 98765..." and "call 91234..." count as the same thing.
3. **Train** (`step2_train.py`): turn each message into numbers with TF-IDF, then compare two models using cross-validation on the training data.
4. **Predict** (`step3_predict.py`): score a new message and show the words that pushed it towards spam.
5. **App** (`app.py`): the same thing in a web page.

## Results

Logistic Regression beat Naive Bayes (F1 0.968 against 0.906 in 5-fold cross-validation).

The original data is from the UK and Singapore, from before 2012, so I added 1,055 Indian messages: 838 scams and 217 genuine
bank messages. This is the same model trained without and with them, tested on messages it had never seen:

| | Without Indian messages | With Indian messages |
|---|---|---|
| Indian scams caught | 123 of 168 (73.2%) | **166 of 168 (98.8%)** |
| Genuine Indian bank messages wrongly flagged | 21 of 43 | **5 of 43** |
| Original spam caught | 121 of 131 (92.4%) | 122 of 131 (93.1%) |
| Original normal messages wrongly flagged | 4 of 904 | 6 of 904 |

Accuracy is left out on purpose. On the original data, a model that always says "not spam" would score about 87% and catch nothing.

### Keeping the test honest

- **Near-copies removed.** Scammers resend one template with tiny changes. 3,634 collected messages became 1,055, so the model is not tested on something it has practically seen.
- **No shortcuts.** The scam data hides details with tags like `<URL>`. A model could learn "`<URL>` means scam" and look brilliant while learning nothing. Real links and hidden links are turned into the same word, and removing those words completely gave equally good Indian results.

## Limitations

- **Genuine service messages are often flagged.** The genuine Indian examples are nearly all bank transactions. On 14 extra messages written by hand, it caught 5 of 7 scams but wrongly flagged 4 of 7 genuine ones: an electricity bill, an Amazon delivery, a debit card dispatch and a KYC reminder. The 5 of 43 above is therefore optimistic for everyday use.
- **Many genuine examples are anonymised or made up**, because nobody publishes their real bank messages.
- **Little Hinglish.** It missed "Bhai aapka lottery laga hai 25 lakh ka" and a fake parcel customs fee.

**Next step:** collect genuine delivery, bill, recharge and KYC messages, with personal details removed.

## Data

- [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Tiago Almeida and José María Gómez Hidalgo, UCI Machine Learning Repository, CC BY 4.0.
- `data/india_sms.csv`, built by `build_india_data.py`. Phone numbers, links, emails and UPI IDs are hidden. Sources and licences are in [data/LICENSES.md](data/LICENSES.md).
