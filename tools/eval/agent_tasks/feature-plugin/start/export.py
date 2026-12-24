import json
import sys

from exporters import FORMATS


def main(argv):
    if len(argv) != 1 or argv[0] not in FORMATS:
        print(f"usage: export.py {'|'.join(sorted(FORMATS))}", file=sys.stderr)
        return 2
    sys.stdout.write(FORMATS[argv[0]]().render(json.load(sys.stdin)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
