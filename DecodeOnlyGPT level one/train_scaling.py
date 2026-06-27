BATCH_SIZE = 64
CONTEXT_LENGTH = 128
TRAIN_SPLIT = 0.9
D_MODEL = 64
NUM_HEADS = 4
HEAD_DIM = D_MODEL // NUM_HEADS
NUM_LAYERS = 4
EVAL_INTERVAL = 500
EVAL_ITERS = 100
MAX_ITERS = 5000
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

chars = sorted(list(set(text)))

vocab_size = len(chars)

stoi = {ch: idx for idx , ch in enumerate(chars)}

itos = {idx: ch for idx , ch in enumerate(chars)}

encoded_text = [stoi[ch] for ch in text]


split_index = int(0.9 * len(encoded_text))
train_data = encoded_text[:split_index]
val_data = encoded_text[split_index:]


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



model = GPTModel(
    vocab_size=vocab_size,
    context_length=CONTEXT_LENGTH,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS
).to(device)


print(
        model.token_embedding.embedding.weight.data_ptr()
    )

print(
        model.lm_head.weight.data_ptr()
    )

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=6e-4
)

print(sum(p.numel() for p in model.parameters()))

@torch.no_grad()
def estimate_loss():
    losses = {}
    model.eval()
    for split in ["train" , "val"]:
        split_losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            if split == "train":
                X, Y = get_batch(train_data)
                # X = X_fixed
                # Y = Y_fixed
            else:
                X, Y = get_batch(val_data)

            X = X.to(device)
            Y = Y.to(device)

            _, loss = model(X, Y)

            split_losses[k] = loss.item()

        losses[split] = split_losses.mean()

    model.train()

    return losses

for step in range(MAX_ITERS):

    #Evaluate
    if step % EVAL_INTERVAL == 0:

        losses = estimate_loss()

        print(
            f"Step {step} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Val Loss: {losses['val']:.4f}"
        )

    

    # Get one batch
    X, Y = get_batch(train_data)

    X = X.to(device)
    Y = Y.to(device)

    # Forward pass
    logits, loss = model(X, Y)

    # Clear previous gradients
    optimizer.zero_grad()

    # Compute gradients
    loss.backward()

    # Update weights
    optimizer.step()

torch.save(
    model.state_dict(),
    "gpt_tiny.pt"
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
