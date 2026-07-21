"""
Загрузка и подготовка датасета Elliptic (Kaggle "Elliptic Data Set")
для обучения TGAT.

СТРУКТУРА ИСХОДНЫХ ФАЙЛОВ (стандартная, как на Kaggle):
    elliptic_txs_features.csv  — БЕЗ заголовка, 167 колонок:
                                  txId, time_step, local_1..local_93, agg_1..agg_72
                                  (это и есть 166 признаков: time_step + 93 + 72)
    elliptic_txs_classes.csv   — С заголовком: txId, class
                                  class ∈ {'1' (illicit), '2' (licit), 'unknown'}
    elliptic_txs_edgelist.csv  — С заголовком: txId1, txId2
                                  направленное ребро txId1 -> txId2 (money flow)

Как получить данные: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
Скачайте архив, распакуйте все три csv в одну папку и укажите её как data_dir.
"""

import os
import numpy as np
import pandas as pd
import torch

from tgat_model import TemporalGraph

NUM_LOCAL_FEATURES = 93
NUM_AGG_FEATURES = 72
NUM_FEATURES = 1 + NUM_LOCAL_FEATURES + NUM_AGG_FEATURES  # 166 (включая time_step)


def load_elliptic(elliptic_data):
    """
    Читает три csv Elliptic и возвращает словарь с готовыми к обучению тензорами.

    Возвращает dict с ключами:
        features   : torch.FloatTensor [num_nodes, 166]  — НЕ стандартизованные
        time_step  : np.ndarray [num_nodes]  int, 1..49
        label      : np.ndarray [num_nodes]  1=illicit, 0=licit, -1=unknown
        edges_src, edges_dst : np.ndarray [num_edges]  индексы узлов (0..num_nodes-1)
        node_ids   : np.ndarray [num_nodes]  исходные txId (для отладки/сабмишенов)
        num_nodes  : int
    """
    feat_path = os.path.join(elliptic_data, "elliptic_txs_features.csv")
    class_path = os.path.join(elliptic_data, "elliptic_txs_classes.csv")
    edge_path = os.path.join(elliptic_data, "elliptic_txs_edgelist.csv")
    for p in (feat_path, class_path, edge_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Не найден файл {p}. Скачайте датасет с "
                f"https://www.kaggle.com/datasets/ellipticco/elliptic-data-set "
                f"и распакуйте все три csv в {elliptic_data}"
            )

    feat_cols = ["txId", "time_step"] + [f"local_{i}" for i in range(NUM_LOCAL_FEATURES)] \
                + [f"agg_{i}" for i in range(NUM_AGG_FEATURES)]
    df_feat = pd.read_csv(feat_path, header=None, names=feat_cols)
    df_class = pd.read_csv(class_path)  # колонки: txId, class
    df_edge = pd.read_csv(edge_path)    # колонки: txId1, txId2

    # Перенумеровываем txId в компактные индексы 0..num_nodes-1
    node_ids = df_feat["txId"].to_numpy()
    id_to_idx = {tx: i for i, tx in enumerate(node_ids)}
    num_nodes = len(node_ids)

    feature_cols = [c for c in feat_cols if c != "txId"]  # 166 штук, включая time_step
    features = torch.tensor(df_feat[feature_cols].to_numpy(), dtype=torch.float32)
    time_step = df_feat["time_step"].to_numpy().astype(np.float32)

    label = np.full(num_nodes, -1, dtype=np.int64)
    class_map = df_class.set_index("txId")["class"].to_dict()
    for tx, cls in class_map.items():
        if tx not in id_to_idx:
            continue
        idx = id_to_idx[tx]
        if str(cls) == "1":
            label[idx] = 1   # illicit
        elif str(cls) == "2":
            label[idx] = 0   # licit
        # 'unknown' -> остаётся -1

    src = df_edge["txId1"].map(id_to_idx)
    dst = df_edge["txId2"].map(id_to_idx)
    valid = src.notna() & dst.notna()
    edges_src = src[valid].to_numpy().astype(np.int64)
    edges_dst = dst[valid].to_numpy().astype(np.int64)

    return {
        "features": features,
        "time_step": time_step,
        "label": label,
        "edges_src": edges_src,
        "edges_dst": edges_dst,
        "node_ids": node_ids,
        "num_nodes": num_nodes,
    }


def standardize_features(features, fit_mask=None):
    """
    Z-score стандартизация признаков (среднее 0, std 1) по каждой колонке.
    fit_mask — булева маска узлов, ПО КОТОРЫМ считать статистики (обычно train,
    чтобы не подсматривать в распределение будущих/тестовых транзакций).
    Если fit_mask=None — считаем по всем узлам (годится только для быстрых
    экспериментов на синтетике; для настоящего train/test так делать не стоит).
    """
    ref = features if fit_mask is None else features[fit_mask]
    mean = ref.mean(dim=0, keepdim=True)
    std = ref.std(dim=0, keepdim=True).clamp_min(1e-6)
    return (features - mean) / std


def build_temporal_graph(edges_src, edges_dst, time_step, num_nodes):
    """
    Строит TemporalGraph как НАПРАВЛЕННЫЙ граф "money flow": для ребра
    src -> dst сохраняем src как ПРЕДШЕСТВЕННИКА dst (см. docstring
    TemporalGraph.add_interaction в tgat_model.py) — чтобы при агрегации
    для dst модель смотрела на src, а не наоборот.
    """
    graph = TemporalGraph(num_nodes)
    for s, d in zip(edges_src, edges_dst):
        t_s = float(time_step[s])
        graph.add_interaction(int(d), int(s), t_s, bidirectional=False)
    graph.finalize()
    return graph


def temporal_split(time_step, train_end=34):
    """
    Стандартное для Elliptic разбиение: time step 1..train_end — train,
    остальные (train_end+1..49) — test. В литературе чаще всего используют
    train_end=34 (первые 34 из 49 шагов).
    Возвращает булевы маски (train_mask, test_mask) по узлам.
    """
    train_mask = time_step <= train_end
    test_mask = time_step > train_end
    return train_mask, test_mask


# ---------------------------------------------------------------------------
# Синтетический датасет с ТОЧНО ТАКОЙ ЖЕ схемой CSV — чтобы можно было
# протестировать весь пайплайн без скачивания настоящих ~100 МБ файлов.
# Использование: make_synthetic_elliptic_csvs("/tmp/synthetic_elliptic")
# затем load_elliptic("/tmp/synthetic_elliptic") работает как с настоящими данными.
# ---------------------------------------------------------------------------
def make_synthetic_elliptic_csvs(out_dir, num_time_steps=10, nodes_per_step=200, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)

    rows_feat, rows_class, rows_edge = [], [], []
    tx_id_counter = 1
    prev_step_ids = []

    for step in range(1, num_time_steps + 1):
        step_ids = list(range(tx_id_counter, tx_id_counter + nodes_per_step))
        tx_id_counter += nodes_per_step

        # ~2% illicit, ~21% licit, остальное unknown — как в реальном датасете
        cls_roll = rng.random(nodes_per_step)
        classes = np.where(cls_roll < 0.02, "1", np.where(cls_roll < 0.23, "2", "unknown"))

        # Небольшая скрытая структура: у illicit-узлов признаки чуть смещены,
        # чтобы обучению было на чём сходиться (как и в примере с TGAT-демо).
        base = rng.normal(0, 1, size=(nodes_per_step, NUM_FEATURES - 1))
        shift = (classes == "1")[:, None] * 1.5
        local_agg = base + shift
        feat_matrix = np.concatenate([np.full((nodes_per_step, 1), step), local_agg], axis=1)

        for i, tx in enumerate(step_ids):
            rows_feat.append([tx] + feat_matrix[i].tolist())
            rows_class.append((tx, classes[i]))

        # Рёбра внутри шага: каждый новый узел с вероятностью ссылается на
        # несколько узлов из ЭТОГО ЖЕ шага (как реальный money flow) —
        # в Elliptic рёбра не пересекают time step.
        for tx in step_ids:
            num_links = rng.integers(0, 4)
            if num_links > 0 and len(step_ids) > 1:
                targets = rng.choice([x for x in step_ids if x != tx], size=min(num_links, len(step_ids) - 1), replace=False)
                for t in targets:
                    if rng.random() < 0.5:
                        rows_edge.append((tx, int(t)))
                    else:
                        rows_edge.append((int(t), tx))

        prev_step_ids = step_ids

    df_feat = pd.DataFrame(rows_feat)
    df_feat.to_csv(os.path.join(out_dir, "elliptic_txs_features.csv"), header=False, index=False)

    df_class = pd.DataFrame(rows_class, columns=["txId", "class"])
    df_class.to_csv(os.path.join(out_dir, "elliptic_txs_classes.csv"), index=False)

    df_edge = pd.DataFrame(rows_edge, columns=["txId1", "txId2"])
    df_edge.to_csv(os.path.join(out_dir, "elliptic_txs_edgelist.csv"), index=False)

    return out_dir


if __name__ == "__main__":
    # Быстрая самопроверка модуля на синтетических данных
    path = make_synthetic_elliptic_csvs("/tmp/synthetic_elliptic", num_time_steps=6, nodes_per_step=100)
    data = load_elliptic(path)
    print("num_nodes:", data["num_nodes"])
    print("features shape:", data["features"].shape)
    print("label distribution:", np.unique(data["label"], return_counts=True))
    print("num edges:", len(data["edges_src"]))

    graph = build_temporal_graph(data["edges_src"], data["edges_dst"], data["time_step"], data["num_nodes"])
    train_mask, test_mask = temporal_split(data["time_step"], train_end=4)
    print("train nodes:", train_mask.sum(), "test nodes:", test_mask.sum())