import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

_models = {
    "en": {
        "tokenizer": AutoTokenizer.from_pretrained("ProsusAI/finbert"),
        "model": AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert"),
        "neg_idx": 1,
        "pos_idx": 0,
    },
    "de": {
        "tokenizer": AutoTokenizer.from_pretrained(
            "scherrmann/GermanFinBert_SC_Sentiment"
        ),
        "model": AutoModelForSequenceClassification.from_pretrained(
            "scherrmann/GermanFinBert_SC_Sentiment"
        ),
        "neg_idx": 0,
        "pos_idx": 2,
    },
}


def measure_batch_scores(texts: list[str], language: str = "en") -> list[float]:
    """
    Measure batch scores for single language

    Args:
        texts: List of article texts to score.
        language: Language code for model routing. Defaults to "en".

    Returns:
        List of sentiment scores in range from -1 to +1, one per article.

    """
    encoded = _models[language]["tokenizer"](
        texts, return_tensors="pt", truncation=True, max_length=512, padding=True
    )
    with torch.no_grad():
        raw = _models[language]["model"](**encoded)
    probs = torch.softmax(raw.logits, dim=-1)
    scores = (
        probs[:, _models[language]["pos_idx"]] - probs[:, _models[language]["neg_idx"]]
    ).tolist()
    return scores


def measure_article_score(text: str, language: str = "en") -> float:
    """Measure score for single article

    Args:
        text: article text.
        language: Language code for model routing. Defaults to "en".

    Returns:
        Sentiment scores in range from -1 to +1, one per article.

    """
    try:
        encoded = _models[language]["tokenizer"](
            text, return_tensors="pt", truncation=True, max_length=512
        )
    except KeyError:
        raise KeyError(f'This model does not support "{language}" language')
    with torch.no_grad():
        raw = _models[language]["model"](**encoded)
    probs = torch.softmax(raw.logits, dim=-1)
    print(probs)
    return (
        probs[0][_models[language]["pos_idx"]] - probs[0][_models[language]["neg_idx"]]
    ).item()


def add_nlp_sentiment_score(df: pd.DataFrame, language: str = "en") -> pd.DataFrame:
    titles = df["title"].tolist()
    scores = []
    for i in range(0, len(titles), 32):
        batch = titles[i : i + 32]
        scores.extend(measure_batch_scores(batch, language))
        if i % 3200 == 0:
            print(f"  {i}/{len(titles)} artykułów...")
    df = df.assign(sentiment_score=scores)
    return df
