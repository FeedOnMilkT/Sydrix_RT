"""Usage: python3 count.py FILE"""

import re
import sys
from collections import Counter


def count_words(text):
    return Counter(re.findall(r"\w+", text.lower()))


def ordered(counts):
    """The most frequent first, the same number by alphabet."""
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def main(argv):
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    with open(argv[0], encoding="utf-8") as f:
        counts = count_words(f.read())
    for word, n in ordered(counts):
        print(f"{n:5d} {word}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
