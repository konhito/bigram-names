# Bigram Names

A small Python name generator inspired by [Andrej Karpathy's makemore](https://github.com/karpathy/makemore). It uses only the Python standard library.

```sh
python bigram.py
python bigram.py names.txt --count 5 --seed 42
```

Use a UTF-8 text file with one name per line to train on your own data. The script counts adjacent character pairs, including transitions at the start and end of each name. To generate a name, it samples each next character in proportion to how often that pair appeared in the training data. It stops at the end marker or at 24 characters.

Because the model only sees one character at a time, it can produce unusual spellings or repeat names from the training set.
