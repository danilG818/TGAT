"""
Рабочий запуск fraud_mlp.py на реальных матрицах TGAT и GAE.

В отличие от блока __main__ внутри fraud_mlp.py (там была синтетика для
демонстрации), здесь — полный путь с настоящими данными: две готовые матрицы
эмбеддингов + метки и train/test-разбиение берутся из самого датасета Elliptic
по txId, а не выдумываются заново.

ЧТО НУЖНО ПОДГОТОВИТЬ ПЕРЕД ЗАПУСКОМ:
    1. tgat_matrix.npy + tgat_node_ids.npy   — уже есть у вас
       (graph_representation_step30.npy / graph_representation_step30_node_ids.npy)
    2. gae_matrix.npy + gae_node_ids.npy      — попросите у товарища ДВА файла:
       саму матрицу эмбеддингов И массив txId в том же порядке, что и строки
       матрицы (без вторго файла выровнять узлы невозможно).
    3. Путь до папки с исходными csv Elliptic (elliptic_txs_features.csv и т.д.)
       — нужен, чтобы достать метки (label) и time_step по каждому txId.
"""

import numpy as np
import torch
from sklearn.metrics import classification_report

from Fraud_mlp import train_fraud_mlp, predict
from Fusion_model  import align_embeddings
from Elleptik_data import load_elliptic, temporal_split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# 1. Пути к файлам — ЗАМЕНИТЕ на свои
# ---------------------------------------------------------------------------
TGAT_MATRIX_PATH = "/content/drive/MyDrive/Colab Notebooks/TGAT/graph_representation_step30.npy"
TGAT_IDS_PATH = "/content/drive/MyDrive/Colab Notebooks/TGAT/graph_representation_step30_node_ids.npy"
GAE_MATRIX_PATH = "/content/drive/MyDrive/Colab Notebooks/TGAT/lg_embeddings.npy"          # матрица товарища
GAE_IDS_PATH = "/content/drive/MyDrive/Colab Notebooks/TGAT/graph_representation_step30_node_ids.npy"                # ⚠️ обязательно нужен — узнайте у товарища,
                                                  # как называется файл с id для его матрицы
ELLIPTIC_DATA_DIR = "./elliptic_data"           # папка с elliptic_txs_*.csv
TRAIN_END_STEP = 34                              # 34 для настоящего датасета Elliptic (49 шагов)

# ---------------------------------------------------------------------------
# 2. Загрузка обеих матриц эмбеддингов
# ---------------------------------------------------------------------------
tgat_matrix = np.load(TGAT_MATRIX_PATH)
tgat_ids = np.load(TGAT_IDS_PATH)
gae_matrix = np.load(GAE_MATRIX_PATH)
gae_ids = np.load(GAE_IDS_PATH)

print(f"TGAT: {tgat_matrix.shape}, GAE: {gae_matrix.shape}")

# ---------------------------------------------------------------------------
# 3. Выравнивание по txId — строка i в обеих матрицах теперь один и тот же узел
# ---------------------------------------------------------------------------
tgat_aligned, gae_aligned, common_ids = align_embeddings(tgat_ids, tgat_matrix, gae_ids, gae_matrix)
print(f"Совпало узлов: {len(common_ids)}")

# ---------------------------------------------------------------------------
# 4. Метки и time_step достаём из исходного датасета по этим же txId
#    (никакого отдельного labels.npy не нужно — у вас его и не было)
# ---------------------------------------------------------------------------
data = load_elliptic(ELLIPTIC_DATA_DIR)
id_to_row = {tx: i for i, tx in enumerate(data["node_ids"])}
rows = np.array([id_to_row[tx] for tx in common_ids])

labels = data["label"][rows]        # -1 = unknown, 0 = licit, 1 = illicit
time_steps = data["time_step"][rows]

labeled_mask = labels >= 0           # без разметки узел нельзя ни обучать, ни проверять
tgat_aligned = tgat_aligned[labeled_mask]
gae_aligned = gae_aligned[labeled_mask]
labels = labels[labeled_mask]
time_steps = time_steps[labeled_mask]

# ---------------------------------------------------------------------------
# 5. Train/test — строго по времени, не случайно
# ---------------------------------------------------------------------------
train_mask, test_mask = temporal_split(time_steps, train_end=TRAIN_END_STEP)
print(f"Train: {train_mask.sum()} узлов, Test: {test_mask.sum()} узлов, "
      f"доля мошеннических в train: {labels[train_mask].mean():.3f}")

# ---------------------------------------------------------------------------
# 6. Обучение и предсказание — как в fraud_mlp.py
# ---------------------------------------------------------------------------
model, *_ = train_fraud_mlp(tgat_aligned, gae_aligned, labels, train_mask, device=device)

probs, verdicts = predict(model, tgat_aligned[test_mask], gae_aligned[test_mask], device=device)

print("\n=== Результат на тестовых узлах ===")
print(classification_report(labels[test_mask], (probs > 0.5).astype(int),
                             target_names=["Не мошенник", "Мошенник"], zero_division=0))

print("Первые 5 вердиктов:", verdicts[:5])
print("Первые 5 вероятностей:", np.round(probs[:5], 3))

# ---------------------------------------------------------------------------
# 7. Сохраняем веса
# ---------------------------------------------------------------------------
torch.save({
    "model_state_dict": model.state_dict(),
    "dim_tgat": tgat_aligned.shape[1],
    "dim_gae": gae_aligned.shape[1],
}, "fraud_mlp.pth")
print("\nВеса сохранены: fraud_mlp.pth")