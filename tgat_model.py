"""
TGAT — Temporal Graph Attention Network
=========================================
Реализация по мотивам статьи:
    Xu, Ruan, Korpeoglu, Kumar, Achan.
    "Inductive Representation Learning on Temporal Graphs", ICLR 2020.
    https://arxiv.org/abs/2002.07962

Состав модуля:
    TimeEncoder            — функциональное кодирование времени (теорема Бохнера)
    TemporalAttentionLayer — один слой темпорального multi-head attention (строительный блок)
    TemporalGraph          — хранилище temporal-графа + сэмплирование соседей "строго из прошлого"
    TGAT                   — полная модель: стек TemporalAttentionLayer, L-hop агрегация,
                              с проекцией "сырых" признаков узла (raw_feature_dim -> node_dim)
    NodeClassifier          — decoder для классификации узла (например, illicit/licit)
    AdjacencyPredictor       — decoder, выдающий матрицу вероятностей связи NxN по набору эмбеддингов
    LinkPredictor           — MLP-декодер для задачи temporal link prediction (обучение с учителем "из графа")
"""

import math
import torch
import torch.nn as nn


class TimeEncoder(nn.Module):
    """
    Функциональное кодирование времени на основе теоремы Бохнера.

    Теорема Бохнера гарантирует, что любое непрерывное сдвиг-инвариантное
    (зависящее только от Δt = t1 - t2) положительно определённое ядро можно
    представить как преобразование Фурье некоторой неотрицательной меры,
    т.е. как ожидание cos(ω(t1 - t2)) по частотам ω. TGAT приближает это
    ожидание конечной суммой по обучаемым частотам omega — получаем
    вектор признаков, кодирующий Δt, который дальше можно скармливать
    линейным слоям наравне с обычными признаками узлов.

    Вход: тензор Δt произвольной формы (..., ), например [batch] или
          [batch, num_neighbors].
    Выход: тот же тензор с добавленной последней размерностью `dimension`.
    """

    def __init__(self, dimension):
        super().__init__()
        if dimension % 2 != 0:
            raise ValueError("dimension должна быть чётной (пара cos/sin на каждую частоту).")
        self.dimension = dimension
        num_freqs = dimension // 2

        # Мультимасштабная инициализация частот: логарифмическая сетка от "быстрых"
        # до очень "медленных" колебаний. Это даёт модели с самого начала обучения
        # доступ к разным временным масштабам, а не только к тому, что случайно
        # выпадет при init N(0,1). Частоты остаются обучаемыми (nn.Parameter) —
        # сетка лишь задаёт хорошую точку старта, как в оригинальной реализации авторов.
        init_freqs = 1.0 / (10 ** torch.linspace(0, 9, num_freqs))
        self.omega = nn.Parameter(init_freqs)

    def forward(self, t):
        orig_shape = t.shape
        t_flat = t.reshape(-1, 1).float()                  # [N, 1]
        angle = t_flat * self.omega.unsqueeze(0)            # [N, num_freqs]
        enc = torch.cat([torch.cos(angle), torch.sin(angle)], dim=-1)  # [N, dimension]
        enc = enc / math.sqrt(self.dimension)
        return enc.reshape(*orig_shape, self.dimension)


class TemporalAttentionLayer(nn.Module):
    """
    Один слой темпорального multi-head attention — строительный блок TGAT.

    Query строится из целевого узла "в момент t" — т.е. из его признаков
    и кодировки Δt=0 (это и есть "сейчас"). Key/Value строятся из соседей
    и кодировки Δt = t - t_соседа (то есть "как давно было это взаимодействие").
    Дальше — обычный scaled dot-product multi-head attention, как в трансформере.

    После attention результат объединяется (merge) с исходными признаками
    целевого узла через residual-подобный FFN-блок — без этого шага узел
    после каждого слоя "забывал" бы собственные признаки, если внимание
    в основном уходит соседям.
    """

    def __init__(self, node_dim, time_dim, num_heads=2, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.time_encoder = TimeEncoder(time_dim)

        self.in_dim = node_dim + time_dim
        if self.in_dim % num_heads != 0:
            raise ValueError(
                f"(node_dim + time_dim) = {self.in_dim} должно делиться нацело "
                f"на num_heads = {num_heads}. Подберите другие node_dim/time_dim/num_heads."
            )
        self.head_dim = self.in_dim // num_heads

        self.query_proj = nn.Linear(self.in_dim, self.in_dim)
        self.key_proj = nn.Linear(self.in_dim, self.in_dim)
        self.value_proj = nn.Linear(self.in_dim, self.in_dim)
        self.attn_dropout = nn.Dropout(dropout)

        # Merge-слой: комбинирует контекст внимания с исходным вектором узла.
        # Аналог residual-связи + 2-слойного FFN из оригинальной статьи/референсного кода.
        self.merger = nn.Sequential(
            nn.Linear(self.in_dim + node_dim, node_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(node_dim, node_dim),
        )

    def forward(self, target_node, target_time, neighbor_nodes, neighbor_times, mask=None):
        """
        target_node:    [batch, node_dim]                 — признаки целевого узла
        target_time:    [batch]                            — момент времени "сейчас" для целевого узла
        neighbor_nodes: [batch, num_neighbors, node_dim]   — признаки соседей
        neighbor_times: [batch, num_neighbors]              — АБСОЛЮТНОЕ время взаимодействия с каждым соседом
        mask:           [batch, num_neighbors] bool, True  — этого соседа нужно игнорировать (паддинг)

        Возвращает: [batch, node_dim] — обновлённое представление целевого узла
        """
        batch_size, num_neighbors, _ = neighbor_nodes.size()

        # 1. Кодируем время: у query Δt=0 ("сейчас"), у соседей Δt = t_target - t_neighbor
        delta_t_self = torch.zeros(batch_size, device=target_node.device)
        delta_t_neighbors = target_time.unsqueeze(1) - neighbor_times  # [batch, num_neighbors]

        time_emb_self = self.time_encoder(delta_t_self)               # [batch, time_dim]
        time_emb_neighbors = self.time_encoder(delta_t_neighbors)      # [batch, num_neighbors, time_dim]

        # 2. Расширенные признаки: узел + время
        q_input = torch.cat([target_node, time_emb_self], dim=-1).unsqueeze(1)  # [batch, 1, in_dim]
        kv_input = torch.cat([neighbor_nodes, time_emb_neighbors], dim=-1)      # [batch, num_neighbors, in_dim]

        Q = self.query_proj(q_input)
        K = self.key_proj(kv_input)
        V = self.value_proj(kv_input)

        # 3. Разбиваем по головам
        Q = Q.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, num_neighbors, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, num_neighbors, self.num_heads, self.head_dim).transpose(1, 2)

        # 4. Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [batch, heads, 1, num_neighbors]

        if mask is not None:
            # Используем конечное большое отрицательное число, а не -inf: если у узла
            # ВСЕ соседи окажутся паддингом, softmax(-inf...-inf) даст NaN, а
            # softmax(finfo.min...finfo.min) корректно даст равномерное (но не NaN)
            # распределение, которое мы затем всё равно обнулим ниже.
            neg_value = torch.finfo(scores.dtype).min
            mask_expanded = mask.unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, num_neighbors]
            scores = scores.masked_fill(mask_expanded, neg_value)

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        context = torch.matmul(attn_weights, V)  # [batch, heads, 1, head_dim]
        context = context.transpose(1, 2).contiguous().view(batch_size, self.in_dim)

        if mask is not None:
            # Узлы без единого known-соседа (например, самое первое событие в истории
            # узла) получают строго нулевой контекст, а не смесь мусорных паддинг-фичей.
            has_any_neighbor = (~mask).any(dim=-1).float().view(-1, 1)
            context = context * has_any_neighbor

        # 5. Merge: комбинируем контекст с исходным представлением узла (residual)
        out = self.merger(torch.cat([context, target_node], dim=-1))
        return out


class TemporalGraph:
    """
    Простое in-memory хранилище temporal-графа для сэмплирования соседей.

    Хранит для каждого узла список (сосед, время) всех его взаимодействий,
    отсортированный по времени. Метод get_temporal_neighbors — сердце
    корректности TGAT: он возвращает те взаимодействия, что случились
    до cut_time. Без этого условия модель во время обучения "подсматривала"
    бы в будущее, и все метрики были бы недостоверны.

    Для направленных графов (money flow, как в Elliptic) храните в adj[v]
    ПРЕДШЕСТВЕННИКОВ v (узлы, чьи рёбра ведут В v), а не то, куда v ведёт
    сам — то есть при ребре u -> v вызывайте add_interaction(v, u, t,
    bidirectional=False). Тогда get_temporal_neighbors(v, ...) будет отдавать
    именно "из кого агрегировать информацию для v", что и нужно для attention.
    """

    def __init__(self, num_nodes):
        self.num_nodes = num_nodes
        self.adj = [[] for _ in range(num_nodes)]  # adj[u] = [(предшественник/сосед, время), ...]

    def add_interaction(self, u, v, t, bidirectional=True):
        """
        Для ненаправленных графов (bidirectional=True, по умолчанию) — обычное
        "u и v взаимодействовали в момент t", видно из обоих узлов.
        Для направленных (bidirectional=False) — трактуйте (u, v, t) буквально
        как "у u появился сосед v" и вызывайте с нужной стороны сами
        (см. docstring класса выше про Elliptic).
        """
        self.adj[u].append((v, t))
        if bidirectional:
            self.adj[v].append((u, t))

    def finalize(self):
        """Сортируем списки соседей по времени — нужно для бинарного поиска ниже."""
        for u in range(self.num_nodes):
            self.adj[u].sort(key=lambda x: x[1])

    def get_temporal_neighbors(self, node, cut_time, num_neighbors=10, inclusive=False):
        """
        Возвращает (без паддинга) до num_neighbors последних по времени соседей
        узла `node`, взаимодействия с которыми случились до cut_time.

        inclusive=False (по умолчанию) — строгое "<", безопасный общий случай
        с непрерывным временем (как в примере обучения на синтетическом графе).

        inclusive=True — нестрогое "<=". Нужно для графов вроде Elliptic, где
        время дискретно (номер time step) и рёбра направленные: если ребро
        u -> v в принципе существует, значит u causally не позже v (выход u
        должен был появиться, чтобы v мог его потратить), даже если у обоих
        одинаковый time step. Строгое "<" в этом случае обрубило бы вообще
        всех соседей внутри одного time step, хотя утечки в будущее тут нет —
        её предотвращает уже сама направленность графа (в get_temporal_neighbors
        должны попадать только ПРЕДШЕСТВЕННИКИ, см. add_interaction ниже).
        """
        neighbors = self.adj[node]
        lo, hi = 0, len(neighbors)
        while lo < hi:
            mid = (lo + hi) // 2
            cond = (neighbors[mid][1] <= cut_time) if inclusive else (neighbors[mid][1] < cut_time)
            if cond:
                lo = mid + 1
            else:
                hi = mid
        valid = neighbors[:lo][-num_neighbors:]  # берём самые недавние
        out_nodes = [v for v, _ in valid]
        out_times = [t for _, t in valid]
        return out_nodes, out_times


class TGAT(nn.Module):
    """
    Полная модель TGAT: стек TemporalAttentionLayer, рекурсивно
    агрегирующих L-hop temporal-окрестность узла (L = num_layers).

    raw_feature_dim / node_features — "сырые" признаки узла произвольной
    размерности (например, 166 фичей транзакции в Elliptic). Модель сама
    проецирует их в рабочую размерность node_dim обучаемым линейным слоем
    (input_proj) — это и даёт "узкое место", через которое градиент дальше
    идёт в attention-слои, и избавляет от требования node_dim == число фичей.
    Если raw_feature_dim не задан — считаем, что node_features уже в нужной
    размерности node_dim (или их нет вовсе — тогда заводится обучаемая с нуля
    таблица эмбеддингов, как в задачах без сторонних признаков).

    freeze_raw_features=True (по умолчанию) — сырые признаки не меняются
    градиентом, дообучается только input_proj. Это разумно, когда признаки —
    осмысленные инженерные фичи (как в Elliptic), а не идентификаторы "с
    потолка": не хотим их портить шумом от случайной инициализации весов.

    inclusive_time — см. TemporalGraph.get_temporal_neighbors: False (строгое
    "<") для непрерывного времени, True для дискретных/направленных графов
    вроде Elliptic (номер time step + causally-корректная направленность рёбер).
    """

    def __init__(self, num_nodes, node_dim, time_dim, num_layers=2,
                 num_heads=2, num_neighbors=10, dropout=0.1,
                 node_features=None, raw_feature_dim=None,
                 freeze_raw_features=True, inclusive_time=False):
        super().__init__()
        self.num_nodes = num_nodes
        self.node_dim = node_dim
        self.num_layers = num_layers
        self.num_neighbors = num_neighbors
        self.inclusive_time = inclusive_time
        # Индекс-заглушка для паддинга: на 1 больше максимального реального индекса узла,
        # никогда не встречается в настоящих данных.
        self.PAD_NODE = num_nodes

        if raw_feature_dim is None:
            raw_feature_dim = node_dim
        self.raw_feature_dim = raw_feature_dim

        if node_features is not None:
            assert node_features.shape == (num_nodes, raw_feature_dim), \
                f"Ожидалась форма ({num_nodes}, {raw_feature_dim}), получено {tuple(node_features.shape)}"
            raw = torch.cat([node_features.float(), torch.zeros(1, raw_feature_dim, device=node_features.device)], dim=0)
        else:
            raw = torch.randn(num_nodes + 1, raw_feature_dim) * 0.1
            raw[self.PAD_NODE].zero_()

        if freeze_raw_features and node_features is not None:
            self.register_buffer("raw_node_features", raw)
        else:
            self.raw_node_features = nn.Parameter(raw)

        self.input_proj = nn.Linear(raw_feature_dim, node_dim)

        self.layers = nn.ModuleList([
            TemporalAttentionLayer(node_dim, time_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

    def compute_embedding(self, graph, nodes, times, layer=None):
        """
        Рекурсивно считает эмбеддинги для списка пар (узел, время),
        используя `layer` слоёв внимания (по умолчанию — все self.num_layers).
        layer=0 — базовый случай: сырые признаки узла, пропущенные через input_proj.
        """
        if layer is None:
            layer = self.num_layers

        device = self.raw_node_features.device
        nodes_t = torch.as_tensor(nodes, dtype=torch.long, device=device)
        times_t = torch.as_tensor(times, dtype=torch.float, device=device)

        node_repr = self.input_proj(self.raw_node_features[nodes_t])  # [batch, node_dim]

        if layer == 0:
            return node_repr

        batch_size = len(nodes)
        neigh_nodes, neigh_times, neigh_mask = [], [], []
        for node, t in zip(nodes, times):
            if node == self.PAD_NODE:
                # У самого паддинг-узла по определению нет соседей — не лезем в граф.
                nb_nodes, nb_times = [], []
            else:
                nb_nodes, nb_times = graph.get_temporal_neighbors(
                    node, t, self.num_neighbors, inclusive=self.inclusive_time
                )
            n_valid = len(nb_nodes)
            pad_len = self.num_neighbors - n_valid
            neigh_nodes.append(nb_nodes + [self.PAD_NODE] * pad_len)
            neigh_times.append(nb_times + [0.0] * pad_len)
            neigh_mask.append([False] * n_valid + [True] * pad_len)

        neigh_nodes_flat = [n for row in neigh_nodes for n in row]
        neigh_times_flat = [t for row in neigh_times for t in row]

        # Рекурсивно считаем эмбеддинги соседей на уровне (layer - 1)
        neighbor_repr = self.compute_embedding(graph, neigh_nodes_flat, neigh_times_flat, layer=layer - 1)
        neighbor_repr = neighbor_repr.view(batch_size, self.num_neighbors, -1)

        neigh_times_tensor = torch.as_tensor(neigh_times, dtype=torch.float, device=device)
        mask_t = torch.as_tensor(neigh_mask, dtype=torch.bool, device=device)

        attn_layer = self.layers[self.num_layers - layer]
        out = attn_layer(node_repr, times_t, neighbor_repr, neigh_times_tensor, mask=mask_t)
        return out

    def forward(self, graph, nodes, times):
        return self.compute_embedding(graph, nodes, times, layer=self.num_layers)


class NodeClassifier(nn.Module):
    """
    Decoder для классификации узла по его эмбеддингу — например, illicit (1)
    против licit (0) в Elliptic. Логит на выходе, без сигмоиды
    (используем nn.BCEWithLogitsLoss, желательно с pos_weight из-за дисбаланса).
    """

    def __init__(self, node_dim, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, embeddings):
        return self.net(embeddings).squeeze(-1)


class AdjacencyPredictor(nn.Module):
    """
    Decoder, выдающий матрицу вероятностей связи по набору эмбеддингов узлов:
    "возможна ли (направленная) связь между узлом i и узлом j".

    По батчу эмбеддингов [N, node_dim] считает логиты [N, N] одним матричным
    умножением: logits[i, j] = <proj_src(emb_i), proj_dst(emb_j)>. Раздельные
    проекции для "источника" и "получателя" делают матрицу несимметричной —
    это важно для направленных графов вроде платежей (i -> j не то же самое,
    что j -> i).

    Обучается на реальных рёбрах графа (label=1) и случайно сэмплированных
    несуществующих парах (label=0) через BCEWithLogitsLoss с pos_weight,
    т.к. настоящих рёбер всегда на порядки меньше, чем всех возможных пар.
    """

    def __init__(self, node_dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or node_dim
        self.src_proj = nn.Linear(node_dim, hidden_dim)
        self.dst_proj = nn.Linear(node_dim, hidden_dim)

    def forward(self, embeddings, embeddings_dst=None):
        """
        embeddings:     [N, node_dim] — эмбеддинги узлов-источников
        embeddings_dst: [M, node_dim] — эмбеддинги узлов-получателей
                         (если не задано — берутся те же embeddings, матрица NxN)
        Возвращает: [N, M] логиты вероятности связи i -> j
        """
        if embeddings_dst is None:
            embeddings_dst = embeddings
        z_src = self.src_proj(embeddings)          # [N, hidden]
        z_dst = self.dst_proj(embeddings_dst)       # [M, hidden]
        return z_src @ z_dst.transpose(0, 1)        # [N, M]


class LinkPredictor(nn.Module):
    """
    Декодер для самостоятельной (self-supervised) задачи temporal link prediction:
    по паре эмбеддингов узлов предсказывает логит вероятности связи между ними.
    Без сигмоиды на выходе — используем nn.BCEWithLogitsLoss.
    """

    def __init__(self, node_dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or node_dim
        self.net = nn.Sequential(
            nn.Linear(node_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, emb_u, emb_v):
        x = torch.cat([emb_u, emb_v], dim=-1)
        return self.net(x).squeeze(-1)


if __name__ == "__main__":
    # Быстрый smoke-test: проверяем формы тензоров на игрушечном графе.
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"Используем устройство: {device}")

    NUM_NODES = 20
    graph = TemporalGraph(NUM_NODES)
    torch.manual_seed(0)
    for i in range(60):
        u, v = torch.randint(0, NUM_NODES, (2,)).tolist()
        if u != v:
            graph.add_interaction(u, v, float(i))
    graph.finalize()

    model = TGAT(num_nodes=NUM_NODES, node_dim=16, time_dim=8,
                 num_layers=2, num_heads=2, num_neighbors=5).to(device)

    batch_nodes = [1, 2, 3, 4]
    batch_times = [30.0, 45.0, 10.0, 59.0]
    out = model(graph, batch_nodes, batch_times)
    print("Выходной тензор:", out.shape)  # ожидаем [4, 16]

    link_predictor = LinkPredictor(node_dim=16).to(device)
    node_classifier = NodeClassifier(node_dim=16).to(device)
    adj_predictor = AdjacencyPredictor(node_dim=16).to(device)

    other_nodes = [5, 6, 7, 8]
    emb_a = model(graph, batch_nodes, batch_times)
    emb_b = model(graph, other_nodes, batch_times)

    link_logits = link_predictor(emb_a, emb_b)
    print("Логиты связи (LinkPredictor):", link_logits.shape)  # ожидаем [4]

    class_logits = node_classifier(emb_a)
    print("Логиты класса (NodeClassifier):", class_logits.shape)  # ожидаем [4]

    adj_logits = adj_predictor(emb_a)
    print("Матрица смежности (AdjacencyPredictor):", adj_logits.shape)  # ожидаем [4, 4]

    # Проверяем, что обратный проход (backward) действительно работает по всем декодерам разом
    loss = (
        torch.nn.functional.binary_cross_entropy_with_logits(link_logits, torch.ones(4, device=device))
        + torch.nn.functional.binary_cross_entropy_with_logits(class_logits, torch.zeros(4, device=device))
        + torch.nn.functional.binary_cross_entropy_with_logits(adj_logits, torch.eye(4, device=device))
    )
    loss.backward()
    print("Backward прошёл успешно, loss =", loss.item())