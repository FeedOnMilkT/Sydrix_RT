import json

from lib import events, text


def main():
    with open("events.json", encoding="utf-8") as f:
        for event in json.load(f):
            print(text.title(events.dispatch(event["type"], event["value"])))


if __name__ == "__main__":
    main()
