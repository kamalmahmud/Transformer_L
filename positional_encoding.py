import numpy as np
import matplotlib.pyplot as plt

#  simple iteration
def positional_encoding(pos: int, d_model: int=512):
    pe = np.zeros(d_model)
    for i in range(0,d_model,2):
        angle = pos / (10000 ** (i / d_model))
        pe[i] = np.sin(angle)
        pe[i+1] = np.cos(angle)
    return pe

# Generate positional encodings for the first 100 positions
positions = np.arange(100)
d_model = 512
pos_encodings = np.array([positional_encoding(pos, d_model) for pos in positions])

# Visualize the positional encodings for 2 dimensions
start = 10  # explore 10, 100, 200, 500
print(pos_encodings[:, start:start+2])

plt.figure(figsize=(14, 8))
plt.plot(positions, pos_encodings[:, start], label="Sine")
plt.plot(positions, pos_encodings[:, start+1], label="Cosine")
plt.xlabel('Position')
plt.ylabel('Encoding')
plt.title('Positional Encoding for the First 2 Dimensions')
plt.legend()
plt.grid(True)
plt.show()

#  vectorized methode
def positional_encoding_matrix(max_pos, d_model, base=10000):
    positions = np.arange(max_pos)[:, np.newaxis]
    div_term = np.exp(np.arange(0,d_model,2) * -(np.log(base)/d_model))
    pos_encoding = np.zeros((max_pos, d_model))
    pos_encoding[:,0::2] = np.sin(positions*div_term)
    pos_encoding[:,1::2] = np.cos(positions*div_term)
    return pos_encoding

def visualize_positional_matrix(max_pos, d_model, base=10000):
    pe_matrix = positional_encoding_matrix(max_pos, d_model, base)
    plt.figure(figsize=(12, 8))
    plt.title(f"Positional Encoding Matrix Heatmap (Base={base})")
    plt.xlabel("Embedding Dimensions")
    plt.ylabel("Position")
    plt.imshow(pe_matrix, cmap='coolwarm', aspect='auto')
    plt.colorbar()
    plt.show()
    # plt.savefig(f'/home/moustafa/Downloads/img.png')


max_pos = 100  # Maximum position (sequence length)
d_model = 80  # Embedding dimensions
base = 10000  # Explore bases: 1, 10, 100, 1000, 10000. Also explore both sin or cos

visualize_positional_matrix(max_pos, d_model, base)
