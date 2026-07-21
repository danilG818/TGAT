"""
Объединение представлений TGAT и (LG)GAE для детекции мошеннических транзакций.

Общая идея: оба ваши товарища на выходе имеют матрицу [N, dim] — по строке
на узел (транзакцию). Задача — свести их в единый ответ "мошенник / не
мошенник" на узел. Модуль даёт две стратегии:

    align_embeddings   — сшивка двух матриц ПО txId (а не по позиции строки!)
    EarlyFusionClassifier — конкатенация эмбеддингов + общая MLP-голова
    StackingMetaClassifier — раздельные классификаторы на каждом виде
                             эмбеддингов + лёгкий мета-классификатор поверх
                             их вероятностей (классический stacking-ансамбль)
"""

import numpy as np
import torch
import torch.nn as nn


def align_embeddings(ids_a, emb_a, ids_b, emb_b):
    """
    Сшивает две матрицы эмбеддингов по общему множеству id (пересечение).

    ids_a, ids_b : array-like исходных id узлов (например, txId), длины N_a и N_b
    emb_a, emb_b : np.ndarray [N_a, dim_a] и [N_b, dim_b] — соответствующие эмбеддинги

    Возвращает: emb_a_aligned [M, dim_a], emb_b_aligned [M, dim_b], common_ids [M]
    где M = размер пересечения id_a и id_b, порядок строк в обеих матрицах
    теперь СОГЛАСОВАН (строка i в обеих матрицах — один и тот же узел).
    """
    ids_a = np.asarray(ids_a)
    ids_b = np.asarray(ids_b)

    idx_a = {tx: i for i, tx in enumerate(ids_a)}
    idx_b = {tx: i for i, tx in enumerate(ids_b)}

    common = sorted(set(ids_a.tolist()) & set(ids_b.tolist()))
    if len(common) == 0:
        raise ValueError(
            "Нет общих id между двумя наборами эмбеддингов. "
            "Проверьте, что оба используют одинаковую нумерацию транзакций (txId)."
        )
    if len(common) < min(len(ids_a), len(ids_b)):
        missing = min(len(ids_a), len(ids_b)) - len(common)
        print(f"[align_embeddings] Внимание: {missing} узлов есть только в одном из "
              f"наборов эмбеддингов и будут отброшены при объединении.")

    rows_a = [idx_a[tx] for tx in common]
    rows_b = [idx_b[tx] for tx in common]
    return emb_a[rows_a], emb_b[rows_b], np.array(common)


def standardize(matrix, mean=None, std=None):
    """Z-score стандартизация. Если mean/std не переданы — считает их по matrix (используйте train!)."""
    if mean is None:
        mean = matrix.mean(axis=0, keepdims=True)
    if std is None:
        std = matrix.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1e-6
    return (matrix - mean) / std, mean, std


class EarlyFusionClassifier(nn.Module):
    """
    Конкатенация двух эмбеддингов узла (TGAT + GAE) -> общая MLP-голова -> логит.

    dim_a, dim_b — размерности двух видов эмбеддингов (например, 80 и 64).
    Раздельные "входные" линейные слои для каждого вида нужны, чтобы модель
    сначала привела оба представления к общему масштабу/размерности, а уже
    потом их складывала/анализировала совместно — это обычно устойчивее,
    чем сразу конкатенировать разномасштабные сырые векторы.
    """

    def __init__(self, dim_a, dim_b, hidden_dim=64, dropout=0.3):
        super().__init__()
        proj_dim = hidden_dim
        self.proj_a = nn.Linear(dim_a, proj_dim)
        self.proj_b = nn.Linear(dim_b, proj_dim)
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, emb_a, emb_b):
        h_a = self.proj_a(emb_a)
        h_b = self.proj_b(emb_b)
        combined = torch.cat([h_a, h_b], dim=-1)
        return self.head(combined).squeeze(-1)


class GatedFusionClassifier(nn.Module):
    """
    Альтернатива EarlyFusionClassifier: вместо простой конкатенации модель
    учит СКАЛЯРНЫЙ гейт (0..1) на узел, определяющий, насколько сильно
    доверять TGAT-представлению против GAE-представления для ЭТОГО
    конкретного узла. Полезно, если, например, у части транзакций мало
    temporal-истории (TGAT менее надёжен), а структура графа вокруг них
    богатая (GAE более надёжен), или наоборот.
    """

    def __init__(self, dim_a, dim_b, hidden_dim=64, dropout=0.3):
        super().__init__()
        proj_dim = hidden_dim
        self.proj_a = nn.Linear(dim_a, proj_dim)
        self.proj_b = nn.Linear(dim_b, proj_dim)
        self.gate = nn.Sequential(
            nn.Linear(dim_a + dim_b, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1), nn.Sigmoid()
        )
        self.head = nn.Sequential(
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(proj_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, emb_a, emb_b):
        g = self.gate(torch.cat([emb_a, emb_b], dim=-1))  # [batch, 1]
        h_a = self.proj_a(emb_a)
        h_b = self.proj_b(emb_b)
        combined = g * h_a + (1 - g) * h_b
        return self.head(combined).squeeze(-1)


class BaseViewClassifier(nn.Module):
    """Простой классификатор на одном виде эмбеддингов — базовая модель для stacking."""

    def __init__(self, dim, hidden_dim=32, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, emb):
        return self.net(emb).squeeze(-1)


class StackingMetaClassifier(nn.Module):
    """
    Классический stacking: два базовых классификатора (по одному на вид
    эмбеддингов) дают свои вероятности, лёгкая мета-модель поверх ДВУХ
    ЧИСЕЛ (p_tgat, p_gae) комбинирует их в финальный ответ.

    include_embeddings=True добавляет к мета-модели ещё и низкоразмерную
    проекцию исходных эмбеддингов (не только вероятности) — небольшой
    компромисс между чистым stacking (только вероятности) и early fusion.
    """

    def __init__(self, dim_a, dim_b, base_hidden=32, meta_hidden=16, dropout=0.2):
        super().__init__()
        self.clf_a = BaseViewClassifier(dim_a, base_hidden, dropout)
        self.clf_b = BaseViewClassifier(dim_b, base_hidden, dropout)
        self.meta = nn.Sequential(
            nn.Linear(2, meta_hidden), nn.ReLU(), nn.Linear(meta_hidden, 1)
        )

    def forward(self, emb_a, emb_b):
        logit_a = self.clf_a(emb_a)
        logit_b = self.clf_b(emb_b)
        p_a = torch.sigmoid(logit_a).unsqueeze(-1)
        p_b = torch.sigmoid(logit_b).unsqueeze(-1)
        meta_input = torch.cat([p_a, p_b], dim=-1)  # [batch, 2]
        final_logit = self.meta(meta_input).squeeze(-1)
        return final_logit, logit_a, logit_b  # финальный + оба базовых (пригодится для аудита/лоссов)