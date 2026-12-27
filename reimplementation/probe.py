"""DESCAPE Probe: supervised regression of candidate attribution signals."""

import torch
from torch import nn
from torch.nn import functional as F


class Probe(nn.Module):
    """Appendix D, Eq. (8). Each [hidden state, token embedding] predicts one scalar."""

    def __init__(self, hidden_size, dropout=0.1):
        super().__init__()
        # 第一层仿射变换：2D -> 256
        # W1: [256, 2D]
        # b1: [256]
        self.first = nn.Linear(2 * hidden_size, 256)
        # 第二层仿射变换：256 -> 128
        # W2: [128, 256]
        # b2: [128]
        self.second = nn.Linear(256, 128)
        # 输出层：128 -> 1
        # W3: [1, 128]
        # b3: [1]
        self.output = nn.Linear(128, 1)
        # 非线性激活函数，增加神经网络的表达能力
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, features):
        """Preserve all leading dimensions, for example [B,K,2D] -> [B,K]."""
        first_hidden = self.first(features)  # [B,K,256]
        first_hidden = self.activation(first_hidden)
        first_hidden = self.dropout(first_hidden)

        second_hidden = self.second(first_hidden)  # [B,K,128]
        second_hidden = self.activation(second_hidden)
        second_hidden = self.dropout(second_hidden)

        prediction = self.output(second_hidden)  # [B,K,1]
        return prediction.squeeze(-1)


@torch.no_grad()
def candidate_features(model, hidden, token_ids):
    """Eq. (4): concatenate the same prefix state with each candidate's input embedding."""
    if hidden.ndim != 2 or token_ids.ndim != 2 or hidden.shape[0] != token_ids.shape[0]:
        raise ValueError("Expected hidden [B,D] and token_ids [B,K] for the same batch")
    candidate_count = token_ids.shape[1]
    embedding_table = model.get_input_embeddings()
    embeddings = embedding_table(token_ids).float()  # [B,K,D]
    if hidden.shape[1] != embeddings.shape[2]:
        raise ValueError("Hidden state and token embedding must have the same width")
    # 实现每一个候选 Token 都能使用同一个上下文 Hidden State 
    prefix_states = hidden.float().unsqueeze(1)  # [B,1,D]
    repeated_states = prefix_states.expand(-1, candidate_count, -1)  # [B,K,D]
    return torch.cat((repeated_states, embeddings), dim=-1)  # [B,K,2D]


def spike_huber_loss(predictions, targets, delta=1.0, beta=2.0):
    """Eq. (3): weight each candidate using its measured signal across the full batch."""
    if predictions.shape != targets.shape or targets.numel() == 0:
        raise ValueError("Predictions and targets must have the same nonempty shape")
    if delta <= 0 or beta < 0:
        raise ValueError("Require a positive Huber threshold and nonnegative beta")

    # 把整个 Batch 中的所有候选 Token 作为独立训练样本，统一计算损失和权重
    predicted = predictions.reshape(-1)
    measured = targets.detach().reshape(-1)
    errors = F.huber_loss(predicted, measured, delta=delta, reduction="none")

    positive_signals = measured.clamp(min=0)
    proportions = torch.softmax(beta * positive_signals, dim=0)
    weights = measured.numel() * proportions
    return (weights * errors).mean()


def train_step(probe, optimizer, features, targets, delta=1.0, beta=2.0):
    """One mini-batch update. Pass an AdamW optimizer built from probe.parameters()."""
    probe.train()
    optimizer.zero_grad()
    predictions = probe(features.detach())
    loss = spike_huber_loss(predictions, targets, delta, beta)
    loss.backward()
    nn.utils.clip_grad_norm_(probe.parameters(), max_norm=1.0)
    optimizer.step()
    return loss.item()
