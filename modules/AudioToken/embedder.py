import torch.nn as nn
from modules.FGA.atten import Atten

class FGAEmbedder(nn.Module):
    """Fine-Grained Attention (FGA) based audio embedding projector.

    Projects pooled audio features to the target embedding space using
    a two-layer MLP followed by FGA-based self-attention pooling.

    Args:
        input_size (int): Input feature dimension (default: 768*3 for concatenated BEATs layers).
        output_size (int): Output embedding dimension (default: 768).
    """
    def __init__(self, input_size=768*3, output_size=768):
        super(FGAEmbedder, self).__init__()
        self.fc1 = nn.Linear(input_size, input_size)
        self.fc2 = nn.Linear(input_size, output_size)
        self.gelu = nn.GELU()
        self.fga = Atten(util_e=[output_size], pairwise_flag=False)

    def forward(self, audio_embs):
        audio_embs = self.fc1(audio_embs)
        audio_embs = self.gelu(audio_embs)
        audio_embs = self.fc2(audio_embs)
        attend = self.fga([audio_embs])[0]
        return attend
