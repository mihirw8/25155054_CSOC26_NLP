DATA_PATH =  "data/tiny_shakespeare.txt"

with open(DATA_PATH, "r" , encoding="utf-8") as file:
    text = file.read()

chars = sorted(list(set(text)))

vocab_size = len(chars)

stoi = {ch: idx for idx , ch in enumerate(chars)}

itos = {idx: ch for idx , ch in enumerate(chars)}

encoded_text = [stoi[ch] for ch in text]