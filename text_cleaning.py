"""Turn links, phone numbers, dates and amounts into plain words.

Why: "Call 09061701461" and "Call 9876543210" mean the same thing to us, but
without this step the model sees two unrelated numbers.

It also keeps the model honest. The Indian scam data arrives with details
already hidden, like "Click <URL>". If we left that tag alone, the model could
learn "<URL> means scam" just because only that dataset contains it. Here a real
link and a hidden link both become the same word, so there is no shortcut.
"""
import re

RULES = [
    # Links: hidden ones, http://..., www..., and short ones like bit.ly/abc
    (r"<url>|https?://\S+|www\.\S+|\b[a-z0-9-]+\.[a-z]{2,6}/\S+", " weblink "),
    (r"<email_address>|\S+@\S+", " emailaddress "),
    # Dates and times: hidden ones, "today", 05/10/2026, 01-Jan-26, 3 May, 9.30 pm
    (r"<date_time>|\b(today|tonight|tomorrow|yesterday)\b", " datetime "),
    (r"\b\d{1,2}[-/.](\d{1,2}|[a-z]{3})[-/.]\d{2,4}\b", " datetime "),
    (r"\b\d{1,2}\s?(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s?(\d{4}|\d{2})?\b", " datetime "),
    (r"\b\d{1,2}[:.]\d{2}\s?[ap]\.?m\b|\b\d{1,2}:\d{2}(:\d{2})?\b", " datetime "),
    # Long numbers, hidden or not, are nearly always phone or reference numbers.
    (r"<(phone_number|us_bank_number|uk_nhs|us_driver_license)>|\+?\d[\d -]{6,}\d", " longnumber "),
    # Any other hidden detail (names, places) carries no information.
    (r"<[a-z_]+>", " "),
    # Everything else with a digit: amounts, OTPs, masked accounts like XX1234.
    (r"\S*\d\S*", " number "),
]
RULES = [(re.compile(pattern), word) for pattern, word in RULES]


def clean_text(text):
    text = text.lower()
    for pattern, word in RULES:
        text = pattern.sub(word, text)
    return text
