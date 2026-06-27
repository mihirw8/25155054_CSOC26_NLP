BATCH_SIZE = 64
CONTEXT_LENGTH = 128
TRAIN_SPLIT = 0.9
D_MODEL = 64
NUM_HEADS = 4
HEAD_DIM = D_MODEL // NUM_HEADS
NUM_LAYERS = 4
EVAL_INTERVAL = 500
EVAL_ITERS = 100
MAX_ITERS = 15000
from models import TokenEmbedding, PositionalEmbedding
from models import MultiHeadAttention
from models import FeedForward
from models import DecoderBlock
from models import GPTModel

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


DATA_PATH =  "data/tiny_shakespeare.txt"

with open(DATA_PATH, "r" , encoding="utf-8") as file:
    text = file.read()

# print("=" * 50)
# print("Tiny Shakespeare Dataset Loaded Successfully!")
# print("=" * 50)

# print(f"Type of data : {type(text)}")
# print(f"Total characters : {len(text)}")

# print("\nFirst 500 characters:\n")
# print(text[:500])
# print(len(set(text)))

chars = sorted(list(set(text)))

vocab_size = len(chars)

# print("\n" + "=" * 50)
# print("Vocabulary Information")
# print("=" * 50)

# print(f"Vocabulary Size : {vocab_size}")

# print("\nCharacters in Vocabulary:\n")
# print(chars)

stoi = {ch: idx for idx , ch in enumerate(chars)}

itos = {idx: ch for idx , ch in enumerate(chars)}



# print("\nFirst 10 Character -> Integer mappings:")

# for ch in chars[:10]:
#     print(f"{repr(ch)} --> {stoi[ch]}")

# print("\nFirst 10 Integer -> Character mappings:")

# for i in range(10):
#     print(f"{i} --> {repr(itos[i])}")

encoded_text = [stoi[ch] for ch in text]

# print("\n" + "=" * 50)
# print("Dataset Encoding Complete")
# print("=" * 50)

# print(f"Type : {type(encoded_text)}")
# print(f"Total Tokens : {len(encoded_text)}")

# print("\nFirst 100 Encoded Tokens:\n")
# print(encoded_text[:100])

split_index = int(0.9 * len(encoded_text))
train_data = encoded_text[:split_index]
val_data = encoded_text[split_index:]

# print("\n" + "=" * 50)
# print("Train / Validation Split")
# print("=" * 50)

# print(f"Total Tokens      : {len(encoded_text)}")
# print(f"Training Tokens   : {len(train_data)}")
# print(f"Validation Tokens : {len(val_data)}")

#batch genrator

import torch

def get_batch(data):

    start_indices = torch.randint(
        low = 0,
        high  = len(data) - CONTEXT_LENGTH - 1,
        size = (BATCH_SIZE,)

    )

    x = torch.stack([
        torch.tensor(data[i:i + CONTEXT_LENGTH])
        for i in start_indices
    ])

    y = torch.stack([
        torch.tensor(data[i + 1:i + CONTEXT_LENGTH +1])
        for i in start_indices
    ])

    return x , y
# # Generate one training batch
X, Y = get_batch(train_data)

# print("\n" + "=" * 50)
# print("Batch Information")
# print("=" * 50)

# print("Input Shape :", X.shape)
# print("Target Shape:", Y.shape)

# print("\nFirst Input Sequence:\n")
# print(X[0])

# print("\nFirst Target Sequence:\n")
# print(Y[0])



# token_embedding = TokenEmbedding(
#     vocab_size=vocab_size,
#     d_model=D_MODEL
# )

# embedded = token_embedding(X)     # <-- This line creates 'embedded'

# # print(embedded.shape)

# position_embedding = PositionalEmbedding(
#     context_length=CONTEXT_LENGTH,
#     d_model=D_MODEL
# )

# pos = position_embedding(embedded)

# # print(pos.shape)


# final_embedding = embedded + pos

# # print(final_embedding.shape)/



# attention = (D_MODEL)

# # scores, V = MultiHeadAttention(final_embedding)

# # print(scores.shape)

# ffn = FeedForward(D_MODEL)

# ffn_output = ffn(final_embedding)

# # print(ffn_output.shape)

# decoder = DecoderBlock(
#     d_model=D_MODEL,
#     num_heads=NUM_HEADS
# )

# decoder_output = decoder(final_embedding)

# print(decoder_output.shape)

model = GPTModel(
    vocab_size=vocab_size,
    context_length=CONTEXT_LENGTH,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS
).to(device)

# X, Y = get_batch(train_data)
# X = X.to(device)
# Y = Y.to(device)
# logits , _ = model(X)


optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3
)
# ---------------------------------------
# Fixed batch for overfitting
# ---------------------------------------

X_fixed, Y_fixed = get_batch(train_data)

X_fixed = X_fixed.to(device)
Y_fixed = Y_fixed.to(device)
# print(logits.shape)
print(sum(p.numel() for p in model.parameters()))



print("\nStarting Overfit-One-Batch Test...\n")

model.train()

for step in range(MAX_ITERS):

    # Always use the SAME batch
    X = X_fixed
    Y = Y_fixed

    logits, loss = model(X, Y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if step % 200 == 0:
        print(
            f"Step {step:5d} | Loss: {loss.item():.6f}"
        )

torch.save(
    model.state_dict(),
    "gpt_tiny_overfit.pt"
)

print("Model Saved Successfully!")

model.eval()
prompt = "ROMEO:\n"

context = torch.tensor(
    [[stoi[c] for c in prompt]],
    dtype=torch.long,
    device=device
)

generated = model.generate(
    context,
    max_new_tokens=500
)

generated = generated[0].tolist()

text = "".join([itos[idx] for idx in generated])

print("\nGenerated Text:\n")
print(text)
