# Bigram Names

I'm following Andrej Karpathy's [makemore tutorial](https://www.youtube.com/watch?v=PaCmpygFfXo). This is my first character-level name generator.

It reads one name per line and counts pairs like `<START> → a`, `a → n`, and `a → <END>`. Each row gives the odds for what comes next. To make a name, the model starts at `<START>`, samples one character at a time from the current row, and stops at `<END>` or 24 characters.

PyTorch's `torch.multinomial` can do this sampling. Given weights `[0.10, 0.60, 0.30]`, it picks index 0, 1, or 2 with those odds. This project uses Python's `random.choices` for the same step.

```sh
python bigram.py --count 5 --seed 42
```
