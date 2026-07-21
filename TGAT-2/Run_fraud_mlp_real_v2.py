import numpy as np
import torch
from sklearn.metrics import classification_report

from Fraud_mlp_v2 import train_fraud_mlp_3, predict_3
from Fusion_model import align_embeddings
from Elleptik_data import load_elliptic, temporal_split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TGAT_MATRIX_PATH = "/content/drive/MyDrive/Colab Notebooks/TGAT/graph_representation_step49.npy"
TGAT_IDS_PATH = "/content/drive/MyDrive/Colab Notebooks/TGAT/graph_representation_step49_node_ids.npy"
GAE_MATRIX_PATH = "/content/drive/MyDrive/Colab Notebooks/TGAT/lg_embeddings.npy"
GAE_IDS_PATH = "/content/drive/MyDrive/Colab Notebooks/TGAT/graph_representation_step49_node_ids.npy"
ELLIPTIC_DATA_DIR = "./elliptic_data"
TRAIN_END_STEP = 34

# 1. Загружаем TGAT и GAE
tgat_matrix = np.load(TGAT_MATRIX_PATH)
tgat_ids = np.load(TGAT_IDS_PATH)
gae_matrix = np.load(GAE_MATRIX_PATH)
gae_ids = np.load(GAE_IDS_PATH)

# 2. Выравниваем их
tgat_aligned, gae_aligned, common_ids = align_embeddings(tgat_ids, tgat_matrix, gae_ids, gae_matrix)

# 3. Загружаем исходный датасет
data = load_elliptic(ELLIPTIC_DATA_DIR)
id_to_row = {tx: i for i, tx in enumerate(data["node_ids"])}
rows = np.array([id_to_row[tx] for tx in common_ids])

# 4. ФОРМИРУЕМ МАТРИЦУ X (Базовые признаки узлов)
base_aligned = data["features"][rows]
print(f"Матрица X (Base) добавлена. Размерность: {base_aligned.shape}")

# Получаем метки и время
labels = data["label"][rows]
time_steps = data["time_step"][rows]

# 5. Фильтрация узлов без разметки (Unknown)
labeled_mask = labels >= 0
base_aligned = base_aligned[labeled_mask]
tgat_aligned = tgat_aligned[labeled_mask]
gae_aligned = gae_aligned[labeled_mask]
labels = labels[labeled_mask]
time_steps = time_steps[labeled_mask]

# 6. Сплит
train_mask, test_mask = temporal_split(time_steps, train_end=TRAIN_END_STEP)

# 7. Обучение
model, *_ = train_fraud_mlp_3(base_aligned, tgat_aligned, gae_aligned, labels, train_mask, device=device)

# 8. Инференс
probs, verdicts = predict_3(model, base_aligned[test_mask], tgat_aligned[test_mask], gae_aligned[test_mask], device=device)

print("\n=== Результат на тестовых узлах ===")
print(classification_report(labels[test_mask], (probs > 0.5).astype(int),
                             target_names=["Не мошенник", "Мошенник"], zero_division=0))

torch.save({
    "model_state_dict": model.state_dict(),
    "dim_base": base_aligned.shape[1],
    "dim_tgat": tgat_aligned.shape[1],
    "dim_gae": gae_aligned.shape[1],
}, "fraud_mlp_3_inputs.pth")
print("\nВеса сохранены: fraud_mlp_3_inputs.pth")
