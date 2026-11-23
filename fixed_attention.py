import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
import random

def set_seed(seed = 17):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)  # For CUDA
    torch.cuda.manual_seed_all(seed)  # For all GPUs, if you are using multi-GPU.

class LimitedAttention(nn.Module):
    def __int__(self,embedding_dim):
        super(LimitedAttention, self).__init__()

    def forward(self, M):
        # Compute dot product between every 2 vectors
        scores = torch.matmul(M,M.T) # 100x13 * 13*100 = 100x100
        scores = F.softmax(scores,dim = -1) # Normalize each row vector
        # Use the weighted matrix to compute contextualized representation
        weighted_M = torch.matmul(scores,M)
        return weighted_M


if __name__ == '__main__':
    words = 100
    dim = 13

    data = nn.Embedding(words,dim).weight
    attention = LimitedAttention(dim)
    new_data = attention(data)

    print(new_data.shape)




