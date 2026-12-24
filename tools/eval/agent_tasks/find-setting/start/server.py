import argparse

from options import load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    options = load(parser.parse_args().config)
    print(f"listening on {options['port']}, timeout {options['timeout']} s")


if __name__ == "__main__":
    main()
