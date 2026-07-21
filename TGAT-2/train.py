import os
import torch
import torch.nn as nn
import numpy as np
from torch.optim import Adam
from sklearn.metrics import f1_score

from tgat_model import TGAT, NodeClassifier
from Elleptik_data import load_elliptic, standardize_features, build_temporal_graph, temporal_split, make_synthetic_elliptic_csvs
from torch.optim.lr_scheduler import ReduceLROnPlateau

device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
print(f"Используем устройство: {device}")

# 1. Загрузка данных
data_dir = "./elliptic_data"
os.makedirs(data_dir, exist_ok=True)

# ПРОВЕРКА: Если реальных данных нет, генерируем синтетику. Если есть - используем их.
feat_path = os.path.join(data_dir, "elliptic_txs_features.csv")
if not os.path.exists(feat_path):
    print("Реальные данные не найдены. Генерируем синтетический датасет для теста...")
    make_synthetic_elliptic_csvs(data_dir, num_time_steps=10, nodes_per_step=200)
else:
    print("Найдены реальные данные Elliptic. Используем их.")

print("Загрузка датасета...")
data = load_elliptic(data_dir)

# 2. Хронологический сплит
# Для реального Elliptic (49 шагов) стандарт - train_end=34. 
# Для синтетики (10 шагов) оставим 5.
is_real_data = (data["time_step"].max() > 20) 
train_end_step = 34 if is_real_data else 5

train_mask, test_mask = temporal_split(data["time_step"], train_end=train_end_step)

# Фильтруем узлы с меткой -1 (unknown)
train_nodes = torch.where(torch.tensor(train_mask) & (torch.tensor(data["label"]) >= 0))[0].tolist()
test_nodes = torch.where(torch.tensor(test_mask) & (torch.tensor(data["label"]) >= 0))[0].tolist()

# 3. Подготовка графа и признаков
print("Построение темпорального графа...")
features = standardize_features(data["features"], fit_mask=train_mask).to(device)
graph = build_temporal_graph(data["edges_src"], data["edges_dst"], data["time_step"], data["num_nodes"])

# 4. Инициализация моделей
node_dim = 80
time_dim = 16
model = TGAT(
    num_nodes=data["num_nodes"],
    node_dim=node_dim,
    time_dim=time_dim,
    num_layers=2,
    num_heads=4,          # Увеличено с 2 для лучшего внимания к разным фичам
    num_neighbors=20,     # Увеличено с 10 для захвата более широкого контекста
    dropout=0.2,          # Усиление регуляризации
    node_features=features,
    raw_feature_dim=features.shape[1],
    freeze_raw_features=True, 
    inclusive_time=True       
).to(device)
classifier = NodeClassifier(node_dim=node_dim, hidden_dim=128, dropout=0.3).to(device)

optimizer = Adam(list(model.parameters()) + list(classifier.parameters()), lr=0.001)

# Динамический расчет pos_weight для BCEWithLogitsLoss
train_labels_np = data["label"][train_nodes]
num_pos = np.sum(train_labels_np == 1)
num_neg = np.sum(train_labels_np == 0)
pos_weight_val = (num_neg / max(num_pos, 1)) * 0.75  # Смягчаем вес
pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32).to(device)
print(f"Дисбаланс классов: Licit={num_neg}, Illicit={num_pos}. pos_weight={pos_weight_val:.2f}")

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# 5. Цикл обучения (С МИНИ-БАТЧАМИ, чтобы не убить память)
epochs = 48
batch_size = 1024 # Для реального Elliptic лучше 512 или 1024
print("\nНачало обучения...")

best_f1 = 0.0

optimizer = Adam(list(model.parameters()) + list(classifier.parameters()), lr=0.001)
# Добавляем планировщик (уменьшает lr в 2 раза, если f1 не растет 3 эпохи подряд)
scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)


for epoch in range(1, epochs + 1):
    model.train()
    classifier.train()
    optimizer.zero_grad()
    
    times = data["time_step"][train_nodes].tolist()
    labels = torch.tensor(data["label"][train_nodes], dtype=torch.float32, device=device)
    
    epoch_loss = 0.0
    num_batches = 0
    
    # Обучаем батчами
    for i in range(0, len(train_nodes), batch_size):
        batch_nodes = train_nodes[i:i+batch_size]
        batch_times = times[i:i+batch_size]
        batch_labels = labels[i:i+batch_size]
        
        embeddings = model(graph, batch_nodes, batch_times)
        logits = classifier(embeddings)
        
        loss = criterion(logits, batch_labels)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad() # Обнуляем градиенты после каждого батча
        
        epoch_loss += loss.item()
        num_batches += 1
        
    avg_loss = epoch_loss / num_batches

    # 6. Валидация (тоже батчами!)
    model.eval()
    classifier.eval()
    all_preds = []
    all_true = []
    
    test_times = data["time_step"][test_nodes].tolist()
    test_labels = data["label"][test_nodes]
    
    with torch.no_grad():
        for i in range(0, len(test_nodes), batch_size):
            batch_nodes = test_nodes[i:i+batch_size]
            batch_times = test_times[i:i+batch_size]
            batch_true = test_labels[i:i+batch_size]
            
            test_emb = model(graph, batch_nodes, batch_times)
            test_logits = classifier(test_emb)
            preds = (torch.sigmoid(test_logits) > 0.5).cpu().numpy()
            
            all_preds.extend(preds)
            all_true.extend(batch_true)
            
    f1 = f1_score(all_true, all_preds)

    old_lr = optimizer.param_groups[0]['lr']

    scheduler.step(f1)

    new_lr = optimizer.param_groups[0]['lr']
    if old_lr != new_lr:
      print(f"Уведомление: Learning Rate снижен с {old_lr} до {new_lr}")
    
    print(f"Эпоха {epoch:2d} | Train Loss: {avg_loss:.4f} | Test F1-Score: {f1:.4f}")

    if f1 > best_f1:
      best_f1 = f1
      torch.save({
          'model': model.state_dict(), 
          'classifier': classifier.state_dict(),
          'node_dim': node_dim,
          'time_dim': time_dim,
          'raw_feature_dim': features.shape[1]
      },  'tgat_elliptic.pth')
    print(f"--> Новая лучшая модель сохранена (F1: {best_f1:.4f})")

# Сохраняем готовую модель
torch.save({
    'model': model.state_dict(), 
    'classifier': classifier.state_dict(),
    'node_dim': node_dim,
    'time_dim': time_dim,
    'raw_feature_dim': features.shape[1]
}, 'tgat_elliptic.pth')
print("Модель сохранена в 'tgat_elliptic.pth'")