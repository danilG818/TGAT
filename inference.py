import torch
import numpy as np
from sklearn.metrics import classification_report

from tgat_model import TGAT, NodeClassifier
from Elleptik_data import load_elliptic, standardize_features, build_temporal_graph, temporal_split

# Универсальная строка для всех файлов
device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
print(f"Запуск инференса на устройстве: {device}")

# 1. Загружаем данные
data_dir = "./elliptic_data"
print("Загрузка графа и признаков...")
data = load_elliptic(data_dir)

# Воспроизводим сплит
is_real_data = (data["time_step"].max() > 20) 
train_end_step = 34 if is_real_data else 5
train_mask, test_mask = temporal_split(data["time_step"], train_end=train_end_step)

test_nodes = torch.where(torch.tensor(test_mask) & (torch.tensor(data["label"]) >= 0))[0].tolist()

# Стандартизация ТОЛЬКО по train (защита от data leakage)
features = standardize_features(data["features"], fit_mask=train_mask).to(device)
graph = build_temporal_graph(data["edges_src"], data["edges_dst"], data["time_step"], data["num_nodes"])

# 2. Загружаем параметры из чекпоинта
print("Загрузка весов из tgat_elliptic.pth...")
checkpoint = torch.load('tgat_elliptic.pth', map_location=device, weights_only=True)

node_dim = checkpoint.get('node_dim', 64)
time_dim = checkpoint.get('time_dim', 16)
raw_feat_dim = checkpoint.get('raw_feature_dim', features.shape[1])

model = TGAT(
    num_nodes=data["num_nodes"],
    node_dim=node_dim,
    time_dim=time_dim,
    num_layers=2,
    num_heads=2,
    node_features=features,
    raw_feature_dim=raw_feat_dim,
    freeze_raw_features=True,
    inclusive_time=True
).to(device)

classifier = NodeClassifier(node_dim=node_dim).to(device)

model.load_state_dict(checkpoint['model'])
classifier.load_state_dict(checkpoint['classifier'])

# 3. Переводим модель в строгий режим оценки
model.eval()
classifier.eval()

# 4. Запуск предсказаний (БАТЧАМИ)
print("Анализ тестовых транзакций...\n")
batch_size = 1024

test_times = data["time_step"][test_nodes].tolist()
test_labels = data["label"][test_nodes]

all_probs = []

with torch.no_grad(): 
    for i in range(0, len(test_nodes), batch_size):
        batch_nodes = test_nodes[i:i+batch_size]
        batch_times = test_times[i:i+batch_size]
        
        # Генерация динамических эмбеддингов
        test_embeddings = model(graph, batch_nodes, batch_times)
        # Получение логитов
        test_logits = classifier(test_embeddings)
        # Перевод в вероятности
        batch_probs = torch.sigmoid(test_logits).cpu().numpy()
        all_probs.extend(batch_probs)

# 5. Финальная обработка результатов
probabilities = np.array(all_probs)
predictions = (probabilities > 0.5).astype(int)

# 6. Вывод подробного отчета
target_names = ["Licit (Легальная)", "Illicit (Фрод)"]
report = classification_report(test_labels, predictions, target_names=target_names, zero_division=0)

print("=== Результаты модели на новых данных (Test Set) ===")
print(report)

def get_graph_embedding(model, graph, data, time_step):
    model.eval()
    
    time_steps_tensor = torch.tensor(data["time_step"]) if isinstance(data["time_step"], np.ndarray) else data["time_step"]

    # 1. Находим все узлы, которые существуют на этот момент (time_step)
    # В датасете Elliptic время обычно дискретно (1..49)
    active_mask = (time_steps_tensor <= time_step)
    
    active_nodes = torch.nonzero(active_mask).squeeze()
    
    if active_nodes.numel() == 0:
        return None
        
    # 2. Получаем эмбеддинги всех активных узлов
    active_times = data["time_step"][active_nodes].tolist()
    
    with torch.no_grad():
        # Получаем векторы для всех узлов, активных до time_step
        embeddings = model(graph, active_nodes.to(device), active_times)
        
        # 3. Агрегация: усредняем все векторы в один (Mean Pooling)
        graph_embedding = torch.mean(embeddings, dim=0)
        
    return graph_embedding.cpu().numpy()

# Пример использования:
t = 30 # Хотим эмбеддинг графа на 30-м шаге
graph_vec = get_graph_embedding(model, graph, data, t)
print(f"Эмбеддинг графа на шаге {t} имеет размер: {graph_vec.shape}")
