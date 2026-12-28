"""Run:  pytest"""
import pytest

from step1_explore import load_data
from step2_train import build_models
from step3_predict import predict


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def model(data):
    return build_models()["Logistic Regression"].fit(data["message"], data["label"] == "spam")


def test_data_is_clean(data):
    assert set(data["label"]) == {"ham", "spam"}
    assert not data.duplicated().any()
    assert data["message"].notna().all()


def test_obvious_spam_is_flagged(model):
    probability, words = predict(model, "WINNER! Claim your free prize, call 09061701461 now")
    assert probability > 0.5
    assert "claim" in [word for word, _ in words]


def test_normal_message_is_not_flagged(model):
    probability, _ = predict(model, "Hey, are we still meeting for lunch tomorrow?")
    assert probability < 0.5


def test_unknown_words_do_not_crash(model):
    probability, words = predict(model, "zzqqxx")
    assert 0 <= probability <= 1
    assert words == []


def test_naive_bayes_also_works(data):
    nb = build_models()["Naive Bayes"].fit(data["message"], data["label"] == "spam")
    probability, words = predict(nb, "Free prize, call now")
    assert 0 <= probability <= 1
    assert words == []
