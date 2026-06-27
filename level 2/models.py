import torch
import torch.nn as nn 
import math
# import torch.nn.functional as F

class TokenEmbedding(nn.Module):

    def __init__(self, vocab_size , d_model):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model
        )

    def forward(self , x):

        return self.embedding(x)
    
class PositionalEmbedding(nn.Module):

    def __init__(self, context_length , d_model):
        super().__init__()

        self.position_embeddings = nn.Parameter(
            torch.randn(context_length, d_model)
        )

    def forward(self, x):
        seq_len = x.size(1)

        return self.position_embeddings[:seq_len]
    

class MultiHeadAttention(nn.Module):

    def __init__(self , d_model, num_heads):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.Wq = nn.Linear(d_model, d_model , bias=False)
        self.Wk = nn.Linear(d_model, d_model , bias=False)
        self.Wv = nn.Linear(d_model, d_model , bias=False)

        self.Wo = nn.Linear(d_model , d_model, bias = False)

    def forward(self, x):
        B, T, D = x.shape


        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        Q = Q.view(B, T, self.num_heads, self.head_dim)
        K = K.view(B, T, self.num_heads, self.head_dim)
        V = V.view(B, T, self.num_heads, self.head_dim)

        Q = Q.transpose(1,2)
        K = K.transpose(1,2)
        V = V.transpose(1,2)


        scores = torch.matmul(
            Q,
            K.transpose(-2,-1)
        )

        scores = scores / math.sqrt(self.head_dim)


        mask = torch.tril(torch.ones(T, T, device=x.device))
        scores = scores.masked_fill(mask == 0, float('-inf'))

        attention_weights = torch.softmax(scores, dim=-1)

        output = torch.matmul(attention_weights, V)

        output = output.transpose(1, 2)
        output = output.contiguous()

        output = output.view(
            B, 
            T,
            self.d_model
        )

        output = self.Wo(output)
        


        return output
    

class FeedForward(nn.Module):

    def __init__(self, d_model):
        super().__init__()

        self.fc1 = nn.Linear(
            d_model, 
            4 * d_model
        )
        self.gelu = nn.GELU()

        self.fc2 = nn.Linear(
            4 * d_model,
            d_model
        )

    def forward(self , x):
        
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.fc2(x)

        return x
    

class DecoderBlock(nn.Module):

    def __init__(self, d_model, num_heads):
        super().__init__()

        self.attention = MultiHeadAttention(
            d_model,
            num_heads
        )

        self.ffn = FeedForward(d_model)

        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):

        attention_output = self.attention(self.ln1(x))
        x = x + attention_output

        ffn_output = self.ffn(self.ln2(x))

        x = x + ffn_output

        return x
    

class GPTModel(nn.Module):

    def __init__(
            self, 
            vocab_size,
            context_length,
            d_model,
            num_heads,
            num_layers
    ):
        super().__init__()

        self.token_embedding = TokenEmbedding(
            vocab_size,
            d_model
        )

        self.position_embedding = PositionalEmbedding(
            context_length,
            d_model
        )

        self.blocks = nn.ModuleList([
            DecoderBlock(
                d_model,
                num_heads
            )
            for _ in range(num_layers)
        ])

        self.ln_final = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False
        )

        self.lm_head.weight = self.token_embedding.embedding.weight

        self.context_length = context_length

    def forward(self,x, targets = None):

        token_embeddings = self.token_embedding(x)
        positional_embeddings = self.position_embedding(token_embeddings)

        x = token_embeddings + positional_embeddings

        for block in self.blocks:
            x = block(x)

        x = self.ln_final(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            logits = logits.reshape(B*T, C)
            targets = targets.reshape(B * T)

            loss = nn.functional.cross_entropy(
                logits,
                targets
            )

        return logits , loss
    
    def generate(self,idx,max_new_tokens):

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.context_length:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = torch.softmax(logits,dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim = 1)

        return idx 
    
    
