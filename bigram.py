import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

START = "<S>"
END = "<E>"


def train(names):
    transitions = defaultdict(Counter)
    for name in names:
        tokens = [START, *name, END]
        for current, following in zip(tokens, tokens[1:]):
            transitions[current][following] += 1
    return transitions


def generate(transitions, random, max_length=24):
    current = START
    name = []
    for _ in range(max_length):
        counts = transitions[current]
        current = random.choices(list(counts), weights=list(counts.values()))[0]
        if current == END:
            break
        name.append(current)
    return "".join(name)


def main():
    parser = argparse.ArgumentParser(description="Generate names with a character language model.")
    parser.add_argument("data", nargs="?", type=Path, default=Path(__file__).with_name("names.txt"))
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--model", choices=("bigram", "mlp"), default="bigram")
    args = parser.parse_args()

    if args.count < 1:
        parser.error("--count must be positive")
    try:
        lines = args.data.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as error:
        parser.error(str(error))

    names = [line.strip().lower() for line in lines if line.strip()]
    if not names:
        parser.error("the training file must contain at least one name")

    if args.model == "mlp":
        try:
            from mlp import samples
        except ModuleNotFoundError as error:
            if error.name == "torch":
                parser.error("MLP mode requires PyTorch. Install it with: python -m pip install torch")
            raise
        for name in samples(names, args.count, args.seed):
            print(name)
        return

    transitions = train(names)
    random = Random(args.seed)
    for _ in range(args.count):
        print(generate(transitions, random))


if __name__ == "__main__":
    main()
