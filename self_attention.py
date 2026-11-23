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

class SelfAttention(nn.Module):
    def __init__(self,input_dim):
        super(SelfAttention,self).__init__()
        self.input_dim = input_dim

        self.query = nn.Linear(input_dim,self.input_dim)
        self.key = nn.Linear(input_dim,input_dim)
        self.value = nn.Linear(input_dim,input_dim)

    def forward(self,M):
        queries = self.query(M)
        keys = self.key(M)
        values = self.value(M)

        # [100, 13] * [13, 100] = [100, 100]
        scores = torch.matmul(queries,keys.T)# / (self.embed_size ** 0.5)
        scores = F.softmax(scores,dim = -1)
        # [100, 100] * [100, 13] = [100, 13]
        weighted_sum = torch.matmul(scores,values)

        return weighted_sum

if __name__ == '__main__':
    # 100 words, each has dimension 13
    words = 100
    dim = 13
    data = nn.Embedding(words, dim).weight
    attn = SelfAttention(dim)
    new_data = attn(data)

    print(new_data.shape)