import torch
from torch import nn
from torch.nn import functional as F

CONTEXT_SIZE = 3


def train(names):
    torch.set_num_threads(1)
    characters = sorted(set("".join(names)))
    indices = {character: index for index, character in enumerate(characters, start=1)}
    contexts, targets = [], []

    for name in names:
        context = [0] * CONTEXT_SIZE
        for target in [*(indices[character] for character in name), 0]:
            contexts.append(context)
            targets.append(target)
            context = [*context[1:], target]

    inputs = torch.tensor(contexts)
    labels = torch.tensor(targets)
    vocab_size = len(characters) + 1
    model = nn.Sequential(
        nn.Embedding(vocab_size, 8),
        nn.Flatten(),
        nn.Linear(CONTEXT_SIZE * 8, 64),
        nn.Tanh(),
        nn.Linear(64, vocab_size),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for _ in range(300):
        batch = torch.randint(len(inputs), (64,))
        loss = F.cross_entropy(model(inputs[batch]), labels[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model.eval(), characters


@torch.no_grad()
def generate(model, characters, max_length=24):
    context = [0] * CONTEXT_SIZE
    name = []
    for _ in range(max_length):
        logits = model(torch.tensor([context])).squeeze(0)
        if not name:
            logits[0] = -torch.inf
        probabilities = logits.softmax(dim=0)
        next_index = torch.multinomial(probabilities, num_samples=1).item()
        if next_index == 0:
            break
        name.append(characters[next_index - 1])
        context = [*context[1:], next_index]
    return "".join(name)


def samples(names, count, seed):
    if seed is not None:
        torch.manual_seed(seed)
    model, characters = train(names)
    for _ in range(count):
        yield generate(model, characters)
