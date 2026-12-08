import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttentionFixed(nn.Module):
    def __init__(self):
        super(CrossAttentionFixed, self).__init__()

    def forward(self, input, output):
        # Compute attention scores: how much each context[i] attends to input[j]
        scores = torch.matmul(output, input.transpose(1, 2))

        # Each output[i] (30 rows) has attention weights over input [j] (20 cols)
        weights = F.softmax(scores, dim=-1)

        # Each output[i] is a weighted sum of input’s vectors,
        #   where the weights come from how similar output[i] is to each input[j].
        # output[i] = ∑_j weights[i, j] * input[j]
        weighted_scores = torch.matmul(weights, input)

        return weighted_scores

class CrossAttentionLearnable(nn.Module):
    def __init__(self, dim):
        """
        Args:
            dim: int - embedding dimension (e.g., 128)
        """
        super(CrossAttentionLearnable, self).__init__()

        self.query_proj = nn.Linear(dim, dim)
        self.key_proj = nn.Linear(dim, dim)
        self.value_proj = nn.Linear(dim, dim)
        self.scale = dim ** 0.5  # for scaled dot-product attention

    def forward(self, input, output):
        Q = self.query_proj(output)
        K = self.key_proj(input)
        V = self.value_proj(input)

        # Compute attention scores: Q @ K.T
        scores = torch.matmul(Q, K.transpose(1, 2)) / self.scale
        weights = F.softmax(scores, dim=-1)
        # Compute attention scores: weighted Q @ V
        attended = torch.matmul(weights, V)
        return attended


if __name__ == '__main__':
    input_english = torch.randn(20, 128)
    output_frensh = torch.randn(30, 128)
    cross_att = CrossAttentionLearnable(128)
    output_frensh_updated = cross_att(input_english, output_frensh)