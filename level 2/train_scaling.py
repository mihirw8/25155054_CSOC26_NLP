import csv
import os

from config import SMALL
CONFIG = SMALL
BATCH_SIZE = CONFIG["batch_size"]

CONTEXT_LENGTH = CONFIG["context_length"]

D_MODEL = CONFIG["d_model"]

NUM_HEADS = CONFIG["num_heads"]

NUM_LAYERS = CONFIG["num_layers"]

MAX_ITERS = CONFIG["max_iters"]

LEARNING_RATE = CONFIG["learning_rate"]

TRAIN_SPLIT = 0.9
HEAD_DIM = D_MODEL // NUM_HEADS
EVAL_INTERVAL = 500
EVAL_ITERS = 10

from models import TokenEmbedding, PositionalEmbedding
from models import MultiHeadAttention
from models import FeedForward
from models import DecoderBlock
from models import GPTModel

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

DATA_PATH =  "data/tiny_shakespeare.txt"

with open(DATA_PATH, "r" , encoding="utf-8") as file:
    text = file.read()

chars = sorted(list(set(text)))

vocab_size = len(chars)

stoi = {ch: idx for idx , ch in enumerate(chars)}

itos = {idx: ch for idx , ch in enumerate(chars)}

encoded_text = [stoi[ch] for ch in text]





DATA_PERCENT = 1.00

split_index = int(0.9 * len(encoded_text))
train_data = encoded_text[:split_index]
train_size = int(len(train_data) * DATA_PERCENT)
train_data = train_data[:train_size]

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


# print(
#         model.token_embedding.embedding.weight.data_ptr()
#     )

# print(
#         model.lm_head.weight.data_ptr()
#     )

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)



def count_non_embedding_params(model):

    total_params = 0

    for name, parameter in model.named_parameters():

        if "embed" in name or "lm_head" in name:
            print(f"Skipped : {name}")
            continue

        print(f"Counted : {name:45} {parameter.numel():8,d}")

        total_params += parameter.numel()
    return total_params

non_embedding_params = count_non_embedding_params(model)



print("=" * 60)
print("Parameter Count")
print("=" * 60)

# print(f"Non-Embedding Parameters : {non_embedding_params:,}")

print("=" * 60)
print("Model Configuration")
print("=" * 60)

print("=" * 60)
print("Data Scaling Experiment")
print("=" * 60)

print(f"Training Samples : {len(train_data):,}")
print(f"Validation Samples : {len(val_data):,}")
print(f"Training Percentage : {DATA_PERCENT*100:.0f}%")

for key, value in CONFIG.items():
    print(f"{key:15}: {value}")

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

os.makedirs("results", exist_ok=True)

csv_path = f"results/small_{int(DATA_PERCENT*100)}.csv"

csv_file = open(csv_path, "w", newline="")

writer = csv.writer(csv_file)

writer.writerow([
    "step",
    "train_loss",
    "val_loss",
    "best_val_loss",
    "non_embedding_params"
])

best_val_loss = float("inf")

for step in range(MAX_ITERS + 1):

    #Evaluate
    if step % EVAL_INTERVAL == 0:

        losses = estimate_loss()
        best_val_loss = min(
            best_val_loss,
            losses["val"].item()
        )

        print(
            f"Step {step} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Val Loss: {losses['val']:.4f}"
        )

        writer.writerow([
            step,
            losses["train"].item(),
            losses["val"].item(),
            best_val_loss,
            non_embedding_params
        ])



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



csv_file.close()
print("=" * 60)
print(f"Best Validation Loss : {best_val_loss:.4f}")
print("=" * 60)

checkpoint_name = (
    f"small_{int(DATA_PERCENT*100)}.pt"
)

torch.save(
    model.state_dict(),
    checkpoint_name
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


