import copy

import torch
import torch.nn as nn


# 小规模全批量计算时，限制CPU线程通常更快
torch.set_num_threads(1)


# ============================================================
# 棋形表
# ============================================================

initial_scores = {
    "000011": 0.04, "000101": 0.04, "000110": 0.04, "000111": 3.0,
    "000112": 0.02, "001001": 0.01, "001010": 0.04, "001011": 3.0,
    "001012": 0.02, "001100": 0.04, "001101": 3.0, "001102": 0.04,
    "001110": 3.0, "001111": 20.0, "001112": 0.04, "010001": 0.01,
    "010010": 0.01, "010011": 0.04, "010012": 0.01, "010100": 0.04,
    "010101": 0.04, "010102": 0.04, "010110": 3.0, "010111": 4.0,
    "010112": 0.04, "011000": 0.04, "011001": 0.04, "011002": 0.04,
    "011010": 3.0, "011011": 4.0, "011012": 0.04, "011100": 3.0,
    "011101": 4.0, "011102": 3.0, "011110": 20.0, "011111": 1000.0,
    "011112": 4.0, "100001": 0.01, "100010": 0.01, "100011": 0.04,
    "100012": 0.01, "100100": 0.01, "100101": 0.04, "100102": 0.01,
    "100110": 0.04, "100111": 3.0, "100112": 0.04, "101000": 0.04,
    "101001": 0.04, "101002": 0.04, "101010": 0.04, "101011": 3.0,
    "101012": 0.04, "101100": 3.0, "101101": 3.0, "101102": 3.0,
    "101110": 4.0, "101111": 20.0, "101112": 4.0, "110000": 0.04,
    "110001": 0.04, "110002": 0.04, "110010": 0.04, "110011": 0.04,
    "110012": 0.04, "110100": 3.0, "110101": 3.0, "110102": 3.0,
    "110110": 4.0, "110111": 5.0, "110112": 4.0, "111000": 3.0,
    "111001": 3.0, "111002": 3.0, "111010": 4.0, "111011": 5.0,
    "111012": 4.0, "111100": 20.0, "111101": 20.0, "111102": 20.0,
    "111110": 1000.0, "111111": 1000.0, "111112": 1000.0, "200011": 0.04,
    "200101": 0.04, "200110": 0.04, "200111": 3.0, "201001": 0.01,
    "201010": 0.04, "201011": 3.0, "201100": 0.04, "201101": 3.0,
    "201110": 3.0, "201111": 20.0, "210001": 0.01, "210010": 0.01,
    "210011": 0.04, "210100": 0.02, "210101": 0.04, "210110": 0.04,
    "210111": 4.0, "211000": 0.02, "211001": 0.04, "211010": 0.04,
    "211011": 4.0, "211100": 0.04, "211101": 4.0, "211110": 4.0,
    "211111": 1000.0
}


# ============================================================
# 数据构造
# ============================================================

def encode(pattern: str) -> list[float]:
    """
    0 ->  0：空位
    1 ->  1：我方棋子
    2 -> -1：对方棋子或棋盘边界
    """
    return [
        -1.0 if value == "2" else float(value)
        for value in pattern
    ]


# 将手工分数转换为离散等级：
# 最低分数 -> 0，第二低分数 -> 1，以此类推
score_levels = sorted(set(initial_scores.values()))

score_to_rank = {
    score: rank
    for rank, score in enumerate(score_levels)
}

rank_to_score = {
    rank: score
    for score, rank in score_to_rank.items()
}

patterns = list(initial_scores.keys())

X = torch.tensor(
    [encode(pattern) for pattern in patterns],
    dtype=torch.float32,
)

y = torch.tensor(
    [
        score_to_rank[initial_scores[pattern]]
        for pattern in patterns
    ],
    dtype=torch.float32,
).unsqueeze(1)

MAX_RANK = len(score_levels) - 1


# 检查棋形表是否包含完整的左右翻转对称关系
for pattern, score in initial_scores.items():
    reverse_pattern = pattern[::-1]

    if reverse_pattern not in initial_scores:
        raise ValueError(
            f"缺少棋形 {pattern} 的左右翻转棋形 {reverse_pattern}"
        )

    if initial_scores[reverse_pattern] != score:
        raise ValueError(
            f"棋形 {pattern} 与 {reverse_pattern} 的分数不相同"
        )


# ============================================================
# 分段损失函数
# ============================================================

class PiecewiseLoss(nn.Module):
    """
    对每个样本，按绝对误差分段：

        |prediction-target| <= 0.2：
            loss = 0
            gradient = 0

        0.2 < |prediction-target| <= 0.5：
            loss = (prediction-target)^2    (MSE)

        |prediction-target| > 0.5：
            loss = |prediction-target|      (L1)

    最后对全部样本取平均。
    """

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        absolute_error = torch.abs(prediction - target)

        mse_mask = (absolute_error > 0.2) & (absolute_error <= 0.5)
        l1_mask = absolute_error > 0.5

        sample_loss = torch.zeros_like(absolute_error)

        # MSE 区域
        sample_loss = torch.where(
            mse_mask,
            (prediction - target) ** 2,
            sample_loss,
        )

        # L1 区域
        sample_loss = torch.where(
            l1_mask,
            absolute_error,
            sample_loss,
        )

        return sample_loss.mean()


loss_function = PiecewiseLoss()


# ============================================================
# 网络：6 -> 8 -> 4 -> 1（97 个参数）
# ============================================================

class PatternNet(nn.Module):

    def __init__(self) -> None:
        super().__init__()

        self.fc1 = nn.Linear(6, 8)
        self.fc2 = nn.Linear(8, 4)
        self.fc3 = nn.Linear(4, 1)

        self.activation = nn.LeakyReLU(
            negative_slope=0.1
        )

        # The authoritative table already includes every reversed pair. The
        # required contract is exact rounded rank, not continuous symmetry.

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)

        return x

    @torch.no_grad()
    def symmetric_initialization(self) -> None:
        """
        只在初始化时对参数进行左右翻转对称化。

        设J_n表示长度为n的翻转矩阵。

        隐藏层满足：

            W = J_out W J_in
            b = J_out b

        输出层满足：

            w = w J_in

        因为训练集本身左右对称，并且使用全批量梯度下降，
        所以从该对称参数点开始训练时，梯度也保持相同对称性。
        """

        # 第一层权重 (16x6)：同时翻转输出维和输入维
        reversed_weight = torch.flip(
            self.fc1.weight,
            dims=(0, 1),
        )

        self.fc1.weight.copy_(
            0.5 * (
                self.fc1.weight
                + reversed_weight
            )
        )

        # 第一层偏置：翻转隐藏单元
        reversed_bias = torch.flip(
            self.fc1.bias,
            dims=(0,),
        )

        self.fc1.bias.copy_(
            0.5 * (
                self.fc1.bias
                + reversed_bias
            )
        )

        # 第二层权重 (9x16)
        reversed_weight = torch.flip(
            self.fc2.weight,
            dims=(0, 1),
        )

        self.fc2.weight.copy_(
            0.5 * (
                self.fc2.weight
                + reversed_weight
            )
        )

        # 第二层偏置
        reversed_bias = torch.flip(
            self.fc2.bias,
            dims=(0,),
        )

        self.fc2.bias.copy_(
            0.5 * (
                self.fc2.bias
                + reversed_bias
            )
        )

        # 输出层权重 (1x9)：只翻转输入维
        reversed_weight = torch.flip(
            self.fc3.weight,
            dims=(1,),
        )

        self.fc3.weight.copy_(
            0.5 * (
                self.fc3.weight
                + reversed_weight
            )
        )


# ============================================================
# 评价指标
# ============================================================

def round_to_rank(
    prediction: torch.Tensor,
) -> torch.Tensor:
    """
    先限制在合法等级区间，再进行通常意义上的四舍五入。

    不使用torch.round，因为torch.round在恰好为x.5时采用
    银行家舍入。
    """
    prediction = prediction.clamp(
        min=0.0,
        max=float(MAX_RANK),
    )

    return torch.floor(prediction + 0.5)


@torch.no_grad()
def evaluate(
    model: nn.Module,
) -> tuple[float, float]:
    model.eval()

    prediction = model(X)

    loss = loss_function(
        prediction,
        y,
    ).item()

    predicted_rank = round_to_rank(prediction)

    acc = (
        predicted_rank
        .eq(y)
        .float()
        .mean()
        .item()
    )

    return loss, acc


def clone_state_dict(
    model: nn.Module,
) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().clone()
        for name, parameter in model.state_dict().items()
    }


def is_better_model(
    candidate_acc: float,
    candidate_loss: float,
    best_acc: float,
    best_loss: float,
) -> bool:
    """
    模型选择规则：

    1. ACC更高的模型更优；
    2. ACC相同时，loss更低的模型更优。
    """
    if candidate_acc > best_acc:
        return True

    if (
        candidate_acc == best_acc
        and candidate_loss < best_loss
    ):
        return True

    return False


# ============================================================
# 单次随机初始化训练
# ============================================================

def train_once(
    seed: int,
    max_steps: int = 1000,
    learning_rate: float = 1e-2,
    patience: int = 10,
    improvement_ratio: float = 0.998,
) -> tuple[PatternNet, float, float, int]:
    """
    单次随机初始化训练。

    早停规则：

    如果当前loss不能下降到此前显著最低值的99.8%以下，
    则认为本轮没有显著改进。

    连续10轮没有显著改进时早停。
    """
    torch.manual_seed(seed)

    model = PatternNet()

    # Adam，不使用weight_decay，不进行正则化
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    # 本次随机初始化中，模型优劣首先按照ACC判断
    initial_loss, initial_acc = evaluate(model)

    best_acc = initial_acc
    best_loss = initial_loss
    best_state = clone_state_dict(model)

    # 用于早停的显著最低loss
    significant_best_loss = initial_loss

    stale_steps = 0
    used_steps = 0

    for step in range(1, max_steps + 1):
        model.train()

        prediction = model(X)

        loss = loss_function(
            prediction,
            y,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        used_steps = step

        # 参数更新后重新计算指标
        current_loss, current_acc = evaluate(model)

        # 本次随机初始化内部的最佳模型也按ACC选择
        if is_better_model(
            candidate_acc=current_acc,
            candidate_loss=current_loss,
            best_acc=best_acc,
            best_loss=best_loss,
        ):
            best_acc = current_acc
            best_loss = current_loss
            best_state = clone_state_dict(model)

        # loss至少降低0.2%，才算显著改进
        if (
            current_loss
            < significant_best_loss * improvement_ratio
        ):
            significant_best_loss = current_loss
            stale_steps = 0
        else:
            stale_steps += 1

        if stale_steps >= patience:
            break

        if current_acc >= 1.0:
            break

    # 恢复本次随机初始化中ACC最高的参数
    model.load_state_dict(best_state)

    final_loss, final_acc = evaluate(model)

    return (
        model,
        final_loss,
        final_acc,
        used_steps,
    )


# ============================================================
# 多次随机初始化
# ============================================================

def train_multiple(
    num_restarts: int = 1000,
    max_steps: int = 1000,
    learning_rate: float = 1e-2,
    patience: int = 10,
    improvement_ratio: float = 0.998,
) -> PatternNet:
    global_best_model = None
    global_best_acc = -1.0
    global_best_loss = float("inf")
    global_best_seed = -1

    total_used_steps = 0
    completed_restarts = 0

    for seed in range(num_restarts):
        model, loss, acc, used_steps = train_once(
            seed=seed,
            max_steps=max_steps,
            learning_rate=learning_rate,
            patience=patience,
            improvement_ratio=improvement_ratio,
        )

        completed_restarts += 1
        total_used_steps += used_steps

        # 全局最优模型首先按照ACC判断
        if is_better_model(
            candidate_acc=acc,
            candidate_loss=loss,
            best_acc=global_best_acc,
            best_loss=global_best_loss,
        ):
            global_best_acc = acc
            global_best_loss = loss
            global_best_seed = seed
            global_best_model = copy.deepcopy(model)

        # 每完成10次随机初始化，输出一次当前结果
        if completed_restarts % 10 == 0:
            average_steps = (
                total_used_steps
                / completed_restarts
            )

            print(
                f"restart={completed_restarts:4d}/{num_restarts} | "
                f"best_seed={global_best_seed:4d} | "
                f"best_ACC={global_best_acc:.2%} | "
                f"best_loss={global_best_loss:.8f} | "
                f"avg_steps={average_steps:.2f}",
                flush=True,
            )

        # 离散任务只要求四舍五入后的等级完全正确。
        if global_best_acc >= 1.0:
            print(
                "\n达到离散等级ACC=100%，提前终止随机搜索。"
            )
            break

    average_steps = (
        total_used_steps
        / completed_restarts
    )

    print("\n训练完成")
    print(f"completed restarts : {completed_restarts}")
    print(f"best seed          : {global_best_seed}")
    print(f"best ACC           : {global_best_acc:.2%}")
    print(f"best loss          : {global_best_loss:.10f}")
    print(f"average used steps : {average_steps:.2f}")

    if global_best_model is None:
        raise RuntimeError("没有得到有效模型。")

    return global_best_model


# ============================================================
# 开始训练
# ============================================================

best_model = train_multiple(
    num_restarts=50,
    max_steps=2500,
    learning_rate=2e-2,
    patience=300,
    improvement_ratio=0.998,
)


# ============================================================
# 推理接口
# ============================================================

@torch.no_grad()
def pattern_score(
    pattern: str,
) -> float:
    """
    返回网络给出的连续相对棋力值。

    示例：
        value = pattern_score("011110")
    """
    if len(pattern) != 6:
        raise ValueError("棋形长度必须为6。")

    if any(value not in "012" for value in pattern):
        raise ValueError("棋形只能包含0、1、2。")

    x = torch.tensor(
        [encode(pattern)],
        dtype=torch.float32,
    )

    best_model.eval()

    return float(best_model(x).item())


@torch.no_grad()
def pattern_rank(
    pattern: str,
) -> int:
    """
    返回四舍五入后的离散棋力等级。
    """
    value = pattern_score(pattern)

    value = max(
        0.0,
        min(float(MAX_RANK), value),
    )

    return int(value + 0.5)


# ============================================================
# 最终评价
# ============================================================

final_loss, final_acc = evaluate(best_model)

with torch.no_grad():
    forward_prediction = best_model(X)
    reverse_prediction = best_model(
        torch.flip(X, dims=(1,))
    )

    symmetry_error = torch.max(
        torch.abs(
            forward_prediction
            - reverse_prediction
        )
    ).item()

print("\n最终模型")
print(f"loss           : {final_loss:.10f}")
print(f"ACC            : {final_acc:.2%}")
print(f"symmetry error : {symmetry_error:.12e}")


# 输出全部棋形的预测结果
with torch.no_grad():
    predictions = best_model(X).squeeze(1)
    predicted_ranks = round_to_rank(
        predictions
    ).to(torch.int64)

results = []

for index, pattern in enumerate(patterns):
    results.append(
        (
            pattern,
            initial_scores[pattern],
            int(y[index].item()),
            float(predictions[index].item()),
            int(predicted_ranks[index].item()),
        )
    )

# 先按真实等级排序，再按预测值排序
results.sort(
    key=lambda item: (
        item[2],
        item[3],
        item[0],
    )
)

print("\n棋形预测结果")
print(
    f"{'pattern':<10}"
    f"{'score':>10}"
    f"{'target':>10}"
    f"{'prediction':>14}"
    f"{'rounded':>10}"
)

for (
    pattern,
    original_score,
    target_rank,
    prediction,
    rounded_rank,
) in results:
    print(
        f"{pattern:<10}"
        f"{original_score:>10.2f}"
        f"{target_rank:>10d}"
        f"{prediction:>14.6f}"
        f"{rounded_rank:>10d}"
    )


# ============================================================
# 保存模型
# ============================================================

torch.save(
    {
        "model_state_dict": best_model.state_dict(),
        "score_levels": score_levels,
        "score_to_rank": score_to_rank,
        "max_rank": MAX_RANK,
    },
    "pattern_net.pt",
)

print("\n模型已保存到 pattern_net.pt")
