import torch
import numpy as np
from sklearn.metrics import classification_report

from tgat_model import TGAT, NodeClassifier
from Elleptik_data import load_elliptic, standardize_features, build_temporal_graph, temporal_split

device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
print(f"Запуск инференса на устройстве: {device}")

data_dir = "./elliptic_data"
print("Загрузка графа и признаков...")
data = load_elliptic(data_dir)

is_real_data = (data["time_step"].max() > 20)
train_end_step = 34 if is_real_data else 5
train_mask, test_mask = temporal_split(data["time_step"], train_end=train_end_step)

test_nodes = torch.where(torch.tensor(test_mask) & (torch.tensor(data["label"]) >= 0))[0].tolist()

features = standardize_features(data["features"], fit_mask=train_mask).to(device)
graph = build_temporal_graph(data["edges_src"], data["edges_dst"], data["time_step"], data["num_nodes"])

print("Загрузка весов из tgat_elliptic.pth...")
checkpoint = torch.load('tgat_elliptic.pth', map_location=device, weights_only=True)

node_dim = checkpoint.get('node_dim', 80)
time_dim = checkpoint.get('time_dim', 16)
raw_feat_dim = checkpoint.get('raw_feature_dim', features.shape[1])

model = TGAT(
    num_nodes=data["num_nodes"], node_dim=node_dim, time_dim=time_dim,
    num_layers=2, num_heads=2, node_features=features, raw_feature_dim=raw_feat_dim,
    freeze_raw_features=True, inclusive_time=True,
).to(device)

# Автоматически узнаем скрытую размерность из сохраненных весов
hidden_dim = checkpoint['classifier']['net.0.weight'].shape[0]

# Инициализируем классификатор с правильной размерностью
classifier = NodeClassifier(node_dim=node_dim, hidden_dim=hidden_dim).to(device)

model.load_state_dict(checkpoint['model'])
classifier.load_state_dict(checkpoint['classifier'])

model.eval(); classifier.eval()

print("Анализ тестовых транзакций...\n")
batch_size = 1024
test_times = data["time_step"][test_nodes].tolist()
test_labels = data["label"][test_nodes]
all_probs = []
with torch.no_grad():
    for i in range(0, len(test_nodes), batch_size):
        batch_nodes = test_nodes[i:i+batch_size]
        batch_times = test_times[i:i+batch_size]
        test_embeddings = model(graph, batch_nodes, batch_times)
        test_logits = classifier(test_embeddings)
        batch_probs = torch.sigmoid(test_logits).cpu().numpy()
        all_probs.extend(batch_probs)

probabilities = np.array(all_probs)
predictions = (probabilities > 0.5).astype(int)
target_names = ["Licit (Легальная)", "Illicit (Фрод)"]
report = classification_report(test_labels, predictions, target_names=target_names, zero_division=0)
print("=== Результаты модели на новых данных (Test Set) ===")
print(report)

def get_graph_representation(model, graph, data, time_step, device, batch_size=1024):
    """
    Возвращает представление ВСЕГО графа на момент time_step в виде матрицы
    [num_active_nodes, node_dim]: одна строка на узел, БЕЗ усреднения —
    каждая строка это отдельный эмбеддинг конкретного узла.

    "Активные" узлы — те, что уже существуют к моменту time_step
    (time_step_узла <= time_step); в Elliptic узел появляется в графе ровно
    в свой time_step и раньше просто не существует, так что эмбеддинг для
    ещё не созданного узла не имеет смысла — поэтому такие узлы в матрицу
    не попадают. Возвращает (matrix, node_indices), где node_indices — это
    индексы узлов (в системе индексации data/graph), соответствующие строкам
    matrix по порядку — по ним всегда можно сопоставить строку с конкретным
    исходным txId через data["node_ids"][node_indices[i]].
    """
    model.eval()
    time_step_arr = np.asarray(data["time_step"])
    active_idx = np.nonzero(time_step_arr <= time_step)[0]  # индексы узлов, а не булева маска
    if active_idx.size == 0:
        return None, None

    active_nodes = active_idx.tolist()          # обычные python int — быстрый путь в compute_embedding
    active_times = time_step_arr[active_idx].tolist()

    chunks = []
    with torch.no_grad():
        for i in range(0, len(active_nodes), batch_size):
            batch_nodes = active_nodes[i:i + batch_size]
            batch_times = active_times[i:i + batch_size]
            emb = model(graph, batch_nodes, batch_times)  # [batch, node_dim]
            chunks.append(emb.cpu())

    matrix = torch.cat(chunks, dim=0).numpy()  # [num_active_nodes, node_dim]
    return matrix, active_idx


t = 49
graph_matrix, node_indices = get_graph_representation(model, graph, data, t, device)
print(f"Представление графа на шаге {t}: матрица {graph_matrix.shape} "
      f"(строк = активных узлов, столбцов = node_dim={node_dim})")

# Сохраняем: саму матрицу и соответствие "строка -> исходный txId", чтобы
# потом можно было связать любую строку с конкретной транзакцией.
# ВАЖНО: были не f-строки ("...{t}..." без f), из-за чего {t} не подставлялось
# и все файлы буквально назывались "graph_representation_step{t}.npy" — исправил.
np.save(f"graph_representation_step{t}.npy", graph_matrix)
np.save(f"graph_representation_step{t}_node_ids.npy", data["node_ids"][node_indices])

# Новое: сохраняем ту же матрицу в человекочитаемый .txt, просто чтобы глазами посмотреть.
# fmt="%.6f" — 6 знаков после запятой на число; для матрицы 1000+ строк x 80 столбцов
# файл получится большим (в текстовом виде это не оптимальный формат для хранения,
# только для просмотра) — при желании возьмите fmt="%.3f" для более компактного файла.
np.savetxt(f"graph_representation_step{t}.txt", graph_matrix, fmt="%.6f")

print(f"Сохранено: graph_representation_step{t}.npy, "
      f"graph_representation_step{t}_node_ids.npy, "
      f"graph_representation_step{t}.txt")