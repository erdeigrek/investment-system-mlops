import pandas as pd
import numpy as np
import pytest
from investment_system.features.nlp_sentiment import measure_article_score


def test_measure_article_score():
    text_en = "APPLE is close to bankruptcy"
    score_en = measure_article_score(text_en, "en")
    assert -1 <= score_en <= 1


def test_routing_uses_different_models():
    text_en = "APPLE is close to bankruptcy"
    score_de = measure_article_score(text_en, "de")
    score_en = measure_article_score(text_en, "en")
    assert score_en != score_de


def test_unsupported_language_raises():
    with pytest.raises(KeyError):
        measure_article_score("Io sono Pawel, Come Va?", "it")
