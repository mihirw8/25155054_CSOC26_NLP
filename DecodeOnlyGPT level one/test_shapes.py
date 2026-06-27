import torch

from models import (
    TokenEmbedding,
    PositionalEmbedding,
    MultiHeadAttention,
    FeedForward,
    DecoderBlock,
    GPTModel
)

# -----------------------
# Configuration
# -----------------------

BATCH_SIZE = 64
CONTEXT_LENGTH = 128
D_MODEL = 64
NUM_HEADS = 4
NUM_LAYERS = 4
VOCAB_SIZE = 65

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("TRANSFORMER SHAPE VERIFICATION")
print("=" * 60)

# ---------------------------------------------------
# Dummy Input
# ---------------------------------------------------

X = torch.randint(
    0,
    VOCAB_SIZE,
    (BATCH_SIZE, CONTEXT_LENGTH),
    device=device
)

print("\nInput Tokens")
print("----------------------")
print("Shape :", X.shape)
print("Dtype :", X.dtype)

assert X.shape == (BATCH_SIZE, CONTEXT_LENGTH)
assert X.dtype == torch.int64

print("✓ Input Test Passed")

# ---------------------------------------------------
# Token Embedding
# ---------------------------------------------------

token_embedding = TokenEmbedding(
    VOCAB_SIZE,
    D_MODEL
).to(device)

embedded = token_embedding(X)

print("\nToken Embedding")
print("----------------------")
print("Shape :", embedded.shape)
print("Dtype :", embedded.dtype)

assert embedded.shape == (
    BATCH_SIZE,
    CONTEXT_LENGTH,
    D_MODEL
)

assert embedded.dtype == torch.float32

print("✓ Token Embedding Passed")

# ---------------------------------------------------
# Positional Embedding
# ---------------------------------------------------

position_embedding = PositionalEmbedding(
    CONTEXT_LENGTH,
    D_MODEL
).to(device)

pos = position_embedding(embedded)

print("\nPositional Embedding")
print("----------------------")
print("Shape :", pos.shape)

assert pos.shape == (
    CONTEXT_LENGTH,
    D_MODEL
)

print("✓ Positional Embedding Passed")

# ---------------------------------------------------
# Add Embeddings
# ---------------------------------------------------

final_embedding = embedded + pos

print("\nCombined Embedding")
print("----------------------")
print("Shape :", final_embedding.shape)

assert final_embedding.shape == (
    BATCH_SIZE,
    CONTEXT_LENGTH,
    D_MODEL
)

print("✓ Combined Embedding Passed")

# ---------------------------------------------------
# Multi Head Attention
# ---------------------------------------------------

mha = MultiHeadAttention(
    D_MODEL,
    NUM_HEADS
).to(device)

attention_output = mha(final_embedding)

print("\nMulti Head Attention")
print("----------------------")
print("Shape :", attention_output.shape)

assert attention_output.shape == (
    BATCH_SIZE,
    CONTEXT_LENGTH,
    D_MODEL
)

print("✓ Multi Head Attention Passed")

# ---------------------------------------------------
# Feed Forward
# ---------------------------------------------------

ffn = FeedForward(
    D_MODEL
).to(device)

ffn_output = ffn(final_embedding)

print("\nFeed Forward")
print("----------------------")
print("Shape :", ffn_output.shape)

assert ffn_output.shape == (
    BATCH_SIZE,
    CONTEXT_LENGTH,
    D_MODEL
)

print("✓ Feed Forward Passed")

# ---------------------------------------------------
# Decoder Block
# ---------------------------------------------------

decoder = DecoderBlock(
    D_MODEL,
    NUM_HEADS
).to(device)

decoder_output = decoder(final_embedding)

print("\nDecoder Block")
print("----------------------")
print("Shape :", decoder_output.shape)

assert decoder_output.shape == (
    BATCH_SIZE,
    CONTEXT_LENGTH,
    D_MODEL
)

print("✓ Decoder Block Passed")

# ---------------------------------------------------
# GPT Model
# ---------------------------------------------------

model = GPTModel(
    vocab_size=VOCAB_SIZE,
    context_length=CONTEXT_LENGTH,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS
).to(device)

logits, loss = model(X, X)

print("\nGPT Model")
print("----------------------")
print("Logits Shape :", logits.shape)
print("Loss :", loss.item())

assert logits.shape == (
    BATCH_SIZE * CONTEXT_LENGTH,
    VOCAB_SIZE
)

assert loss is not None

print("✓ GPT Model Passed")

print("\n" + "=" * 60)
print("ALL SHAPE TESTS PASSED SUCCESSFULLY")
print("=" * 60)