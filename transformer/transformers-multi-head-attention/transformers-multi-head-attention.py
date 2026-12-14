import torch
import math

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model) and the dtype of Q.
    """
    sentences, words, d_model = Q.shape
    d_head = d_model // num_heads
    #1. Linear projection
    q = Q @ W_q
    k = K @ W_k
    v = V @ W_v

    #2. Split into heads
    q = q.reshape(sentences, words, num_heads, d_head).transpose(1, 2)
    k = k.reshape(sentences, words, num_heads, d_head).transpose(1, 2)
    v = v.reshape(sentences, words, num_heads, d_head).transpose(1, 2)

    #3. Scaled dot-product scores
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_head)

    #4. Softmax over keys
    weights = torch.softmax(scores, dim = -1)

    #5. Weighted sum of values
    out = weights @ v

    #6. Merge heads
    out = out.transpose(1, 2).reshape(sentences, words, d_model)

    #7. Output projection
    out = out @ W_o
    return out.to(Q.dtype)
    pass
