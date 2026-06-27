import torch

from models import GPTModel

# ----------------------------------
# Configuration
# ----------------------------------

VOCAB_SIZE = 65
CONTEXT_LENGTH = 8
D_MODEL = 64
NUM_HEADS = 4
NUM_LAYERS = 4

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = GPTModel(
    vocab_size=VOCAB_SIZE,
    context_length=CONTEXT_LENGTH,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS
).to(device)

model.eval()

# ----------------------------------
# Two sequences
# ----------------------------------

seq1 = torch.tensor(
    [[1,2,3,4]],
    device=device
)

seq2 = torch.tensor(
    [[1,2,3,5]],
    device=device
)

with torch.no_grad():

    out1, _ = model(seq1)

    out2, _ = model(seq2)

# reshape back

out1 = out1.view(1,4,VOCAB_SIZE)

out2 = out2.view(1,4,VOCAB_SIZE)

print("="*50)

print("Comparing Outputs")

print("="*50)

for t in range(4):

    same = torch.allclose(
        out1[:,t,:],
        out2[:,t,:],
        atol=1e-6
    )

    print(f"Token {t} : {same}")