python3 - <<'EOF'
s = open("count.py").read()
head, _ = s.split("def main(argv):")
head = head.replace('"""Usage: python3 count.py FILE"""\n\nimport re', '"""Counts the words of a file."""\n\nimport argparse\nimport json\nimport re')
open("count.py", "w").write(head + '''def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--top", type=int)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    with open(args.file, encoding="utf-8") as f:
        rows = ordered(count_words(f.read()))[: args.top]
    if args.json:
        print(json.dumps(dict(rows), ensure_ascii=False))
    else:
        for word, n in rows:
            print(f"{n:5d} {word}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
''')
EOF
