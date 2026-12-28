"""Run:  pytest"""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from step1_explore import load_check_messages, load_data, load_india_data
from step2_train import build_models, is_spam, verdict
from step3_predict import predict
from text_cleaning import clean_text


@pytest.fixture(scope="module")
def data():
    return pd.concat([load_data(), load_india_data()])


@pytest.fixture(scope="module")
def model(data):
    return build_models()["Logistic Regression"].fit(data["message"], is_spam(data))


@pytest.mark.parametrize("load", [load_data, load_india_data])
def test_data_is_clean(load):
    df = load()
    assert set(df["label"]) == {"ham", "spam"}
    assert not df.duplicated().any()
    assert df["message"].notna().all()


def test_india_data_has_no_phone_numbers_or_ids():
    messages = load_india_data()["message"]
    assert not messages.str.contains(r"\d{7,}").any()
    assert not messages.str.contains(r"\S@\S").any()


def test_real_and_hidden_details_look_the_same():
    """Otherwise the model could spot scams just by the hidden-detail tags."""
    real = "Click http://sbi-kyc.example/x or call 9876543210 today"
    hidden = "Click <URL> or call <PHONE_NUMBER> <DATE_TIME>"
    assert clean_text(real).split() == clean_text(hidden).split()


def test_amounts_are_not_mistaken_for_dates():
    assert "datetime" not in clean_text("Rs 5000 and Rs.2343.23 paid")


# These messages were written for this test. They are not in the training data.
@pytest.mark.parametrize("message", [
    "WINNER! Claim your free prize, call 09061701461 now",
    "Dear customer, your SBI account will be blocked today. Update your KYC now: http://sbi-kyc.example",
    "Your electricity will be disconnected tonight at 9.30 pm. Call our officer immediately",
])
def test_scam_is_flagged(model, message):
    assert predict(model, message)[0] > 0.5


@pytest.mark.parametrize("message", [
    "Hey, are we still meeting for lunch tomorrow?",
    "Rs.450.00 debited from A/c XX4321 on 12-11-26 to VPA shop@okaxis. UPI Ref 512345678901. Not you? Call 18001234567",
    "Your OTP is 482913. Do not share it with anyone.",
])
def test_genuine_message_is_not_flagged(model, message):
    assert predict(model, message)[0] < 0.5


@pytest.mark.parametrize("message", [
    "Out for delivery: your Flipkart package will be delivered today by 8 PM.",
    "Dear customer, your SBI debit card has been dispatched. Track on YONO app.",
    "Your refund of Rs 799 for the returned item has been initiated. -Myntra",
])
def test_everyday_service_message_is_not_called_spam(model, message):
    assert verdict(predict(model, message)[0]) != "spam"


def test_verdict_has_three_answers():
    assert [verdict(p) for p in (0.1, 0.29, 0.3, 0.6, 0.89, 0.9, 1.0)] == [
        "normal", "normal", "not sure", "not sure", "not sure", "spam", "spam"
    ]


def test_check_messages_are_not_in_the_training_data(data):
    seen = set(data["message"].map(clean_text))
    assert not seen & set(load_check_messages()["message"].map(clean_text))


def test_words_are_explained(model):
    words = [word for word, _ in predict(model, "Claim your prize at http://win.example")[1]]
    assert "claim" in words
    assert "weblink" not in words


def test_unknown_words_do_not_crash(model):
    probability, words = predict(model, "zzqqxx")
    assert 0 <= probability <= 1
    assert words == []


def test_naive_bayes_also_works(data):
    nb = build_models()["Naive Bayes"].fit(data["message"], is_spam(data))
    probability, words = predict(nb, "Free prize, call now")
    assert 0 <= probability <= 1
    assert words == []


def test_app_works_without_a_saved_model(monkeypatch):
    """A new server starts with no model.joblib."""
    monkeypatch.setattr("step2_train.MODEL_PATH", "does-not-exist.joblib")
    app = AppTest.from_file("app.py", default_timeout=60).run()
    assert not app.exception
    app.text_area[0].set_value("Your SIM will be blocked today, call 9876543210 to update KYC")
    app.button[0].click().run()
    assert "Looks like spam" in app.error[0].value
