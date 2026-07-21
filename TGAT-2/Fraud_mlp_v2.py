import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report

class FraudMLP_3(nn.Module):
    """Конкатенация [Base | TGAT | GAE] -> MLP -> логит."""
    def __init__(self, dim_base, dim_tgat, dim_gae, hidden_dim=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_base + dim_tgat + dim_gae, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, base_emb, tgat_emb, gae_emb):
        x = torch.cat([base_emb, tgat_emb, gae_emb], dim=-1)
        return self.net(x).squeeze(-1)


def train_fraud_mlp_3(base_matrix, tgat_matrix, gae_matrix, labels, train_mask, epochs=200, lr=1e-3, device="cpu"):
    base_t = torch.tensor(base_matrix, dtype=torch.float32, device=device)
    tgat_t = torch.tensor(tgat_matrix, dtype=torch.float32, device=device)
    gae_t = torch.tensor(gae_matrix, dtype=torch.float32, device=device)
    labels_t = torch.tensor(labels, dtype=torch.float32, device=device)
    train_idx = torch.tensor(np.nonzero(train_mask)[0], device=device)

    model = FraudMLP_3(base_matrix.shape[1], tgat_matrix.shape[1], gae_matrix.shape[1]).to(device)

    n_pos = labels_t[train_idx].sum().clamp_min(1)
    n_neg = len(train_idx) - n_pos
    pos_weight = (n_neg / n_pos).clamp(max=50.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(base_t[train_idx], tgat_t[train_idx], gae_t[train_idx])
        loss = criterion(logits, labels_t[train_idx])
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 20 == 0:
            print(f"эпоха {epoch + 1}/{epochs}, loss={loss.item():.4f}")

    return model, base_t, tgat_t, gae_t, labels_t

@torch.no_grad()
def predict_3(model, base_matrix, tgat_matrix, gae_matrix, device="cpu", threshold=0.5):
    model.eval()
    base_t = torch.tensor(base_matrix, dtype=torch.float32, device=device)
    tgat_t = torch.tensor(tgat_matrix, dtype=torch.float32, device=device)
    gae_t = torch.tensor(gae_matrix, dtype=torch.float32, device=device)
    probs = torch.sigmoid(model(base_t, tgat_t, gae_t)).cpu().numpy()
    verdicts = np.where(probs > threshold, "Мошенник", "Не мошенник")
    return probs, verdicts
