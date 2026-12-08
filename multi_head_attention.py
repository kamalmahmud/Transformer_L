import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(MultiHeadAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads

        assert self.head_dim * heads == embed_size

        self.values = nn.Linear(self.embed_size, self.embed_size)
        self.keys = nn.Linear(self.embed_size, self.embed_size)
        self.queries = nn.Linear(self.embed_size, self.embed_size)
        self.fc_out = nn.Linear(self.embed_size, self.embed_size)


    def forward(self, query, keys, values):
        B, seq_len, _ = query.shape

        # Transform and Split for K heads (k=8)
        # [7, 100, 512] => [7, 8, 100, 64] : each head concludes based on 64 features
        # Dimension now is [B, heads, seq_len, head_dim]
        query = self.queries(query).view(B,seq_len,self.heads,self.head_dim).transpose(1, 2)
        print(query.shape)
        keys = self.keys(keys).view(B,seq_len,self.heads,self.head_dim).transpose(1, 2)
        print(keys.shape)
        values = self.values(values).view(B,seq_len,self.heads,self.head_dim).transpose(1, 2)
        print(values.shape)

        # [B, heads, seq_len, head_dim] x [B, heads, head_dim, seq_len] -> [B, heads, seq_len, seq_len]
        # [7, 8, 100, 64] x [7, 8, 64, 100] => [7, 8, 100, 100]
        scores = torch.matmul(query, keys.transpose(-2, -1)) / self.head_dim**0.5
        scores = torch.softmax(scores, dim=-1) # [7, 8, 100, 100]
        # [7, 8, 100, 100] x [7, 8, 100, 64] = [7, 8, 100, 64]
        out = torch.matmul(scores, values)

        # Reshape and combine heads
        out = out.transpose(1, 2).contiguous().view(B,seq_len,self.heads * self.head_dim)

        return  self.fc_out(out)


# Dummy input for demonstration
B, seq_len, embed_size, heads = 7, 100, 512, 8
dummy_values = torch.randn(B, seq_len, embed_size)

dummy_keys = torch.randn(B, seq_len, embed_size)

dummy_queries = torch.randn(B, seq_len, embed_size)


# Initialize the MultiHeadAttention module
multi_head_attn = MultiHeadAttention(embed_size=embed_size, heads=heads)

# Forward pass
output = multi_head_attn(dummy_queries, dummy_keys,dummy_values )
print("Output shape:", output.shape)  # Expected: [B, seq_len, embed_size]
