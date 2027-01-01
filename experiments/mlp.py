"""Small language-model experiment on the Penn Treebank."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


class VariationalDropout(nn.Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p
        self.mask = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0:
            return x
        if self.mask is None or self.mask.size() != x.size():
            self.mask = x.new_empty(x.size()).bernoulli_(1 - self.p) / (1 - self.p)
        return x * self.mask

    def reset_mask(self):
        self.mask = None


class WeightDrop(nn.Module):
    """WeightDrop (DropConnect) for recurrent weights."""
    def __init__(self, module: nn.Module, weight_names: list[str], dropout: float = 0.0):
        super().__init__()
        self.module = module
        self.weight_names = weight_names
        self.dropout = dropout
        self._setup()

    def _setup(self):
        for name in self.weight_names:
            w = getattr(self.module, name)
            del self.module._parameters[name]
            self.module.register_parameter(name + '_raw', nn.Parameter(w.data))

    def _set_weights(self):
        for name in self.weight_names:
            raw = getattr(self.module, name + '_raw')
            if self.training and self.dropout > 0:
                w = F.dropout(raw, p=self.dropout, training=True)
            else:
                w = raw
            setattr(self.module, name, w)

    def forward(self, *args, **kwargs):
        self._set_weights()
        return self.module(*args, **kwargs)

    def reset_dropout_masks(self):
        pass


class TinyLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_size: int,
        hidden_size: int,
        dropout: float = 0.5,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.rnn = nn.GRU(
            embedding_size,
            hidden_size,
            batch_first=True,
            num_layers=1,
        )
        self.output = nn.Linear(hidden_size, vocab_size, bias=False)
        self.dropout = VariationalDropout(dropout)
        self.tie_weights = tie_weights

        if tie_weights:
            if hidden_size != embedding_size:
                raise ValueError(
                    "When tying weights, hidden_size must equal embedding_size"
                )
            self.output.weight = self.embedding.weight

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        embedded = self.dropout(self.embedding(tokens))
        hidden, _ = self.rnn(embedded)
        hidden = self.dropout(hidden)
        return self.output(hidden)

    def reset_dropout_masks(self):
        self.dropout.reset_mask()


def build_vocabulary(train_path: Path) -> dict[str, int]:
    vocabulary = {"<unk>": 0}
    with train_path.open(encoding="utf-8") as train_file:
        for line in train_file:
            for token in line.split():
                if token not in vocabulary:
                    vocabulary[token] = len(vocabulary)
    return vocabulary


def encode_split(dataset_path: Path, vocabulary: dict[str, int]) -> torch.Tensor:
    tokens = []
    with dataset_path.open(encoding="utf-8") as dataset_file:
        for line in dataset_file:
            tokens.extend(vocabulary.get(token, vocabulary["<unk>"]) for token in line.split())
    return torch.tensor(tokens, dtype=torch.long)


def batches(tokens: torch.Tensor, batch_size: int, sequence_length: int):
    usable = len(tokens) - 1
    usable -= usable % (batch_size * sequence_length)
    if usable < batch_size * sequence_length:
        raise ValueError("Not enough PTB tokens for one training batch")

    inputs = tokens[:usable].view(batch_size, -1)
    targets = tokens[1:usable + 1].view(batch_size, -1)
    for start in range(0, inputs.size(1), sequence_length):
        x = inputs[:, start:start + sequence_length]
        y = targets[:, start:start + sequence_length]
        if x.size(1) != sequence_length:
            break
        yield x, y


@torch.no_grad()
def perplexity(model: TinyLM, tokens: torch.Tensor, batch_size: int,
               sequence_length: int) -> float:
    model.eval()
    total_loss = 0.0
    count = 0
    for x, y in batches(tokens, batch_size, sequence_length):
        logits = model(x)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1)
        )
        total_loss += loss.item() * y.numel()
        count += y.numel()
    return math.exp(total_loss / count)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=".data/penn-treebank",
        help="directory containing ptb.train.txt and ptb.valid.txt",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--embedding-size", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.root)
    train_path = dataset_root / "ptb.train.txt"
    valid_path = dataset_root / "ptb.valid.txt"
    if not train_path.is_file() or not valid_path.is_file():
        raise FileNotFoundError(
            f"Penn Treebank train/validation files not found in {dataset_root}"
        )

    vocabulary = build_vocabulary(train_path)
    train_tokens = encode_split(train_path, vocabulary)
    valid_tokens = encode_split(valid_path, vocabulary)

    model = TinyLM(len(vocabulary), args.embedding_size, args.hidden_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        count = 0
        for x, y in batches(train_tokens, args.batch_size, args.sequence_length):
            optimizer.zero_grad()
            logits = model(x)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * y.numel()
            count += y.numel()

        train_ppl = math.exp(total_loss / count)
        valid_ppl = perplexity(
            model, valid_tokens, args.batch_size, args.sequence_length
        )
        print(
            f"epoch={epoch} train_ppl={train_ppl:.2f} "
            f"valid_ppl={valid_ppl:.2f}"
        )


if __name__ == "__main__":
    main()
