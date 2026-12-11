import torch


class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

def get_batch(data: torch.Tensor, batch_size: int, seq_len: int):
    max_start = len(data) - seq_len - 1
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i : i + seq_len] for i in ix])
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix])
    return x, y


if __name__ == "__main__":
    text = "first principles build strong engineers. " * 20
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)

    x, y = get_batch(data, batch_size=4, seq_len=8)
    print("vocab_size:", tok.vocab_size)
    print("x shape:", x.shape, "| y shape:", y.shape)
    print("x[0]:", repr(tok.decode(x[0].tolist())))
    print("y[0]:", repr(tok.decode(y[0].tolist())))