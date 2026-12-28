"""Step 1: look at the data before training anything.

Run:  python step1_explore.py
"""
import csv

import pandas as pd

DATA_PATH = "data/sms.tsv"
INDIA_DATA_PATH = "data/india_sms.csv"
CHECK_PATH = "data/check_messages.csv"


def load_data(path=DATA_PATH):
    """Read the messages and drop exact duplicates.

    Duplicates matter: if the same message lands in both the training and the
    test set, the model is tested on something it has already seen, and the
    score looks better than it really is.
    """
    # QUOTE_NONE: some messages contain a lone " which would otherwise make
    # pandas glue several messages together.
    df = pd.read_csv(
        path, sep="\t", names=["label", "message"], quoting=csv.QUOTE_NONE
    )
    return df.drop_duplicates().reset_index(drop=True)


def load_india_data(path=INDIA_DATA_PATH):
    """Indian scams and genuine messages (see build_india_data.py)."""
    return pd.read_csv(path)


def load_check_messages(path=CHECK_PATH):
    """Messages written by hand to check the model. Never train on these."""
    return pd.read_csv(path)


def main():
    raw_rows = sum(1 for _ in open(DATA_PATH, encoding="utf-8"))
    df = load_data()
    print(f"Messages in file:         {raw_rows}")
    print(f"After removing duplicates: {len(df)}\n")

    print("How many of each kind?")
    print(df["label"].value_counts().to_string())
    spam_share = (df["label"] == "spam").mean()
    print(f"Spam share: {spam_share:.1%}")
    print(f"A model that always says 'ham' would be {1 - spam_share:.1%} accurate!\n")

    # Simple clues that might separate spam from normal messages (ham).
    df["length"] = df["message"].str.len()
    df["digits"] = df["message"].str.count(r"\d")
    df["has_link"] = df["message"].str.contains(r"http|www\.", case=False)
    print("Average clues per message:")
    print(df.groupby("label")[["length", "digits", "has_link"]].mean().round(2))

    print("\nIndian messages:")
    print(load_india_data()["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
