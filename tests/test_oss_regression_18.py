import pytest

from fnd.decision import HeuristicSystemOne


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Police said the viral claim was not real and warned people not to share it.", "news_report"),
        ("The movie is a fictional story about a fictional town.", "news_report"),
        ("This article discusses humour in modern politics and satire magazines.", "news_report"),
        ("The museum opened an exhibition on political humor.", "news_report"),
        ("Witnesses described a parody of a popular song.", "news_report"),
        ("A new satirical film premieres this week.", "news_report"),
        ("Officials say the email was a spoof.", "news_report"),
        ("SATIRE: The town votes to cancel Mondays.", "satire_parody"),
        ("[Parody] The town votes to cancel Mondays.", "satire_parody"),
        ("This article is satire. The town votes to cancel Mondays.", "satire_parody"),
    ],
)
def test_satire_labels_and_ordinary_prose(text, expected):
    assert HeuristicSystemOne().classify_content(text).content_type == expected
