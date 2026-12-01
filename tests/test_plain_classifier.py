"""The label rule and the monotonicity check of train/plain_classifier.py (no data, no GPU needed).

    python3 tests/test_plain_classifier.py        (or: pytest tests/test_plain_classifier.py)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))

import plain_classifier as P  # noqa: E402


def test_labels_and_monotone_check():
    P.check()


if __name__ == "__main__":
    test_labels_and_monotone_check()
