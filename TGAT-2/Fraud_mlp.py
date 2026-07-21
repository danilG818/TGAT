"""
Простой fusion-классификатор: две готовые матрицы представлений графа
(TGAT и GAE, обе [N, dim], строки СООТВЕТСТВУЮТ ОДНИМ И ТЕМ ЖЕ узлам
в одном и том же порядке) -> конкатенация -> MLP -> мошенник / не мошенник.

ВАЖНО: этот скрипт предполагает, что строка i в tgat_matrix и строка i
в gae_matrix — это ОДИН И ТОТ ЖЕ узел. Если порядок узлов у вас и товарища
может отличаться, сначала сшейте матрицы по txId (align_embeddings из
fusion_model.py), а уже потом подавайте сюда — иначе классификатор будет
учиться на случайно перепутанных парах и результат будет мусорным.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report


class FraudMLP(nn.Module):
    """Конкатенация [TGAT | GAE] -> MLP -> логит (мошенник=1 / не мошенник=0)."""

    def __init__(self, dim_tgat, dim_gae, hidden_dim=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_tgat + dim_gae, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, tgat_emb, gae_emb):
        x = torch.cat([tgat_emb, gae_emb], dim=-1)
        return self.net(x).squeeze(-1)  # логит, без сигмоиды (используем BCEWithLogitsLoss)


def train_fraud_mlp(tgat_matrix, gae_matrix, labels, train_mask, epochs=100, lr=1e-3, device="cpu"):
    """
    tgat_matrix, gae_matrix : np.ndarray [N, dim] — уже выровненные по узлам
    labels                  : np.ndarray [N]      — 0 (licit) / 1 (illicit)
    train_mask               : np.ndarray [N] bool — какие строки использовать для обучения

    Возвращает обученную модель.
    """
    tgat_t = torch.tensor(tgat_matrix, dtype=torch.float32, device=device)
    gae_t = torch.tensor(gae_matrix, dtype=torch.float32, device=device)
    labels_t = torch.tensor(labels, dtype=torch.float32, device=device)
    train_idx = torch.tensor(np.nonzero(train_mask)[0], device=device)

    model = FraudMLP(tgat_matrix.shape[1], gae_matrix.shape[1]).to(device)

    # Мошеннических транзакций почти всегда сильно меньше — компенсируем через pos_weight,
    # иначе модель просто научится всегда предсказывать "не мошенник".
    n_pos = labels_t[train_idx].sum().clamp_min(1)
    n_neg = len(train_idx) - n_pos
    pos_weight = (n_neg / n_pos).clamp(max=50.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(tgat_t[train_idx], gae_t[train_idx])
        loss = criterion(logits, labels_t[train_idx])
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 20 == 0:
            print(f"эпоха {epoch + 1}/{epochs}, loss={loss.item():.4f}")

    return model, tgat_t, gae_t, labels_t


@torch.no_grad()
def predict(model, tgat_matrix, gae_matrix, device="cpu", threshold=0.5):
    """
    Возвращает (probabilities, verdicts) для КАЖДОЙ строки:
    probabilities — вероятность мошенничества [N]
    verdicts      — список строк "Мошенник" / "Не мошенник" [N]
    """
    model.eval()
    tgat_t = torch.tensor(tgat_matrix, dtype=torch.float32, device=device)
    gae_t = torch.tensor(gae_matrix, dtype=torch.float32, device=device)
    probs = torch.sigmoid(model(tgat_t, gae_t)).cpu().numpy()
    verdicts = np.where(probs > threshold, "Мошенник", "Не мошенник")
    return probs, verdicts


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Пример использования на синтетических данных — замените три строки
    # ниже на загрузку ваших реальных матриц и меток.
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tgat_matrix = np.load("/content/drive/MyDrive/Colab Notebooks/TGAT/graph_representation_step30.npy")   # ваша матрица [N, 80]
    gae_matrix = np.load("/content/drive/MyDrive/Colab Notebooks/TGAT/lg_embeddings.npy")                   # матрица товарища [N, 64] (например)
    labels = np.load("labels.npy")                                # 0/1 на каждый узел
    model, *_ = train_fraud_mlp(tgat_matrix, gae_matrix, labels, train_mask, device=device)

    probs, verdicts = predict(model, tgat_matrix[test_mask], gae_matrix[test_mask], device=device)
    print("\n=== Результат на тестовых узлах ===")
    print(classification_report(labels[test_mask], (probs > 0.5).astype(int),
                                 target_names=["Не мошенник", "Мошенник"], zero_division=0))

    print("Первые 5 вердиктов:", verdicts[:5])
    print("Первые 5 вероятностей:", np.round(probs[:5], 3))

    torch.save({
        "model_state_dict": model.state_dict(),
        "dim_tgat": tgat_matrix.shape[1],
        "dim_gae": gae_matrix.shape[1],
    }, "/home/claude/fraud_mlp.pth")
    print("\nВеса сохранены: fraud_mlp.pth")