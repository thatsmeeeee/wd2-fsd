"""Action-history-only baseline for testing visual shortcut claims."""

from __future__ import annotations

from torch import Tensor, nn


class HistoryOnlyPolicy(nn.Module):
    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.gru = nn.GRU(4, hidden_dim, batch_first=True)
        self.steer_head = nn.Linear(hidden_dim, 3)
        self.pedal_head = nn.Linear(hidden_dim, 2)

    def forward(self, history: Tensor) -> tuple[Tensor, Tensor]:
        state, _ = self.gru(history)
        final = state[:, -1]
        return self.steer_head(final), self.pedal_head(final)
