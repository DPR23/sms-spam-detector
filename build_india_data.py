"""Build data/india_sms.csv: Indian scam messages plus genuine ones.

You do not need to run this; the finished file is already in data/.
It is here so anyone can see exactly where the messages came from.

Run:  python build_india_data.py
"""
import io
import json
import re
import tarfile
import urllib.request

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from text_cleaning import clean_text

# Each source is pinned to one exact version, so the result never changes.
SOURCES = {
    "smishing_imc25": ("reportsmishing/Smishing-Dataset-IMC25", "a6175560b57387199871e51fbef6bc523d2516b4"),
    "bank_sms_parser": ("harshsingh-io/indian-bank-sms-parser", "e5363133cb41d8bf5f0ddf2c1ab1231dade89bb3"),
    "smsledger": ("safwanpp/smsledger", "8e0bbba570d7e7c1d77b55982fec891439e7a857"),
    "txnparse": ("akshar2324/txnparse", "0f23d6663f48b3411fc65689a455424279fe78aa"),
}
OUTPUT = "data/india_sms.csv"
HAND_CHECKED = "data/hand_checked_rows.json"

# Test cases in txnparse that are not normal messages from a real bank:
# a fake alert, a loan advert, an unclear KYC notice, and broken amounts.
TXNPARSE_NOT_GENUINE = {
    "EDGE_FAKE_BANK_TEXT", "EDGE_PROMO", "EDGE_KYC", "EDGE_TRUNCATED",
    "EDGE_NEGATIVE_AMOUNT", "EDGE_ZERO_AMOUNT", "EDGE_AMBIGUOUS_AMOUNTS",
}

# Scam reports are messy: some people report genuine messages by mistake.
# Keep a report only if it uses one of the usual scam stories.
SCAM_STORY = re.compile(
    r"block|suspen|deactiv|disconnect|dis-connect|dlsconnect|expire|pending|reject"
    r"|\bwon\b|winner|lottery|lucky|prize|crore|selected|congrat"
    r"|part.?time|job|earn|loan|credited with|be credited|withdraw it|reward|points"
    r"|k\W?y\W?c|pan\W?(?:card|no|number)|aadha?ar",
    re.IGNORECASE,
)
# Removed after reading the list by hand: genuine notices, or a person's name.
REMOVED_BY_HAND = re.compile(
    r"Google is re-verifying|debited on your sbi Credit Card|looking to rent"
    r"|Attempted delivery|VISHAL KUMAR|CHOUHAN"
)
LOOKS_GENUINE = re.compile(r"\botp\b|one.?time password|pickup|picked up|out for delivery|vaccin", re.IGNORECASE)


# Fake parcel and part-time job scams look the same in every country, and few
# Indian ones were reported, so these are taken from the whole dataset.
PARCEL_SCAM = re.compile(
    r"\bfee|\bpay\b|address|redeliver|re-deliver|customs|reschedul|\bheld\b|on hold|unable|failed|missed",
    re.IGNORECASE,
)
PARCEL_GENUINE = re.compile(
    r"ekart|myntra|flipkart|delhivery|out for delivery|\botp\b|cons no|refil|credit rating", re.IGNORECASE
)
JOB_SCAM = re.compile(
    r"(?:part.?time|work(?:ing)? from home|youtube (?:video|channel)|per day|daily (?:salary|income|wage))"
    r".*(?:whats.?app|telegram|contact|earn|salary|<URL>|\bjob\b)",
    re.IGNORECASE | re.DOTALL,
)


def download(source):
    """Return {file path: contents} for one GitHub repository."""
    repo, version = SOURCES[source]
    url = f"https://codeload.github.com/{repo}/tar.gz/{version}"
    with urllib.request.urlopen(url) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()))
    return {
        member.name.split("/", 1)[1]: archive.extractfile(member).read()
        for member in archive
        if member.isfile()
    }


def research_messages():
    """Messages from the research dataset, in three groups.

    1. Scams found by rule: a scam story sent from an ordinary Indian number.
    2. Messages picked by reading them one by one. People sometimes report a
       genuine message by mistake, and those are gold: real deliveries, bills,
       OTPs and KYC notices. Anything doubtful was left out. The row numbers
       are in data/hand_checked_rows.json.
    3. Fake parcel and job scams from any country.
    """
    everything = pd.read_csv(io.BytesIO(download("smishing_imc25")["dataset/final_dataset_output.csv"]))
    with open(HAND_CHECKED) as file:
        picked = json.load(file)

    table = everything.dropna(subset=["text"])
    # Real banks send from names like "VM-SBIINB". A "bank" texting from an
    # ordinary Indian mobile number is a strong sign of a scam.
    table = table[(table["original_network_country"] == "IND") & (table["language"] == "English")]
    table = table[table["text"].str.contains(SCAM_STORY) & ~table["text"].str.contains(LOOKS_GENUINE)]
    table = table[~table["text"].str.contains(REMOVED_BY_HAND)]

    rows = [("spam", text, "smishing_imc25") for text in table["text"]]
    rows += [("spam", everything["text"][i], "smishing_imc25") for i in picked["scam"]]
    rows += [("ham", everything["text"][i], "smishing_imc25") for i in picked["genuine"]]

    english = everything[everything["language"] == "English"].dropna(subset=["text"])
    text = english["text"]
    parcel = (
        (english["scam_type"] == "delivery")
        & text.str.contains("<URL>")
        & text.str.contains(PARCEL_SCAM)
        & ~text.str.contains(PARCEL_GENUINE)
    )
    chosen = text[(parcel | text.str.contains(JOB_SCAM)) & (text.str.len() < 400)]
    rows += [("spam", message, "smishing_imc25_world") for message in chosen]
    return rows


def parser_messages():
    """Genuine bank messages from the tests of three open-source SMS parsers."""
    rows = []
    for path, content in sorted(download("bank_sms_parser").items()):
        # "exbank" is a made-up bank that documents the file format.
        if path.startswith("tests/fixtures/") and path.endswith(".json") and "/exbank/" not in path:
            rows.append(("ham", json.loads(content)["text"], "bank_sms_parser"))
    for path, content in sorted(download("smsledger").items()):
        if path.startswith("corpus/") and path.endswith(".json"):
            rows += [("ham", item["text"], "smsledger") for item in json.loads(content)]
    corpus = download("txnparse")["src/test/resources/corpus/bank-sms-samples.json"]
    for case in json.loads(corpus)["cases"]:
        if case["id"] not in TXNPARSE_NOT_GENUINE:
            rows.append(("ham", case["sms"], "txnparse"))
    return rows


def hide_details(text):
    """Hide links, emails, UPI IDs and long numbers, so nobody's data is published."""
    text = re.sub(r"(?:https?|whatsapp)://\S+|www\.\S+", "<URL>", text)
    text = re.sub(r"(?:<\w+>|[\w.*-]+)@[\w.]+", "<EMAIL_ADDRESS>", text)
    text = re.sub(r"\+?\d{0,4}-?\d{7,}|\b\d{3,5}X{2,}\d+\b", "<PHONE_NUMBER>", text)
    # A first name after a greeting: "Hi Ravi" becomes "Hi".
    text = re.sub(r"\b(Hi|Hello) \(?[A-Z][a-z]+\)?", r"\1", text)
    # Vehicle and ticket numbers.
    text = re.sub(r"\b[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4,5}\b|\b(?=\w*\d)[A-Z0-9]{17}\b", "XX", text)
    text = re.sub(r"\b(PNR:?\s?)(?=\w*\d)\w+", r"\1XX", text)
    # Fake shop names in the genuine messages would be an accidental giveaway.
    text = re.sub(r"\b(example|test\w*)\b", "", text, flags=re.IGNORECASE)
    return " ".join(text.split())


def drop_near_copies(rows, limit=0.8):
    """Keep a message only if it is not almost the same as one already kept.

    Scammers send one template with tiny changes. If one copy were used for
    training and another for testing, the test would be far too easy.
    """
    texts = [clean_text(text) for _, text, _ in rows]
    grid = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit_transform(texts)
    similarity = (grid @ grid.T).toarray()
    kept = []
    for i in range(len(rows)):
        if not kept or similarity[i, kept].max() < limit:
            kept.append(i)
    return [rows[i] for i in kept]


def main():
    rows = [(label, hide_details(text), source) for label, text, source in research_messages() + parser_messages()]
    rows = [row for row in rows if len(row[1]) >= 25]
    unique = drop_near_copies(rows)
    table = pd.DataFrame(unique, columns=["label", "message", "source"])
    table.to_csv(OUTPUT, index=False)
    print(f"Collected {len(rows)} messages, kept {len(table)} after removing near-copies.")
    print(table.groupby(["label", "source"]).size().to_string())


if __name__ == "__main__":
    main()
