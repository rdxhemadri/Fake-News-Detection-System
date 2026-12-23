import sqlite3

import pytest

from fnd.factcheck_index import build_index


def test_streaming_index_rolls_back_if_feed_is_interrupted(tmp_path):
    db = tmp_path / "factcheck.db"
    original = {"@type": "ClaimReview", "claimReviewed": "First claim"}
    assert build_index(iter([original]), db) == 1

    def interrupted_feed():
        yield {"@type": "ClaimReview", "claimReviewed": "Different claim"}
        raise ValueError("invalid feed")

    with pytest.raises(ValueError, match="invalid feed"):
        build_index(interrupted_feed(), db)

    with sqlite3.connect(db) as connection:
        rows = connection.execute("SELECT text FROM claim_reviews").fetchall()
    assert rows == [("First claim",)]
