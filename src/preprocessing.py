
import re
import html

def clean_text(text, max_chars=10000):
    if not isinstance(text, str):
        text = ""

    text = html.unescape(text)

    text = text.lower()

    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(r"```", " ", text)

    text = re.sub(r"[#*_~>`]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    text = text[:max_chars]

    return text


def prepare_text(df):
    df = df.copy()

    df["text"] = (
        df["title"].fillna("") + " " +
        df["body"].fillna("")
    )

    df["text"] = df["text"].apply(clean_text)

    return df
