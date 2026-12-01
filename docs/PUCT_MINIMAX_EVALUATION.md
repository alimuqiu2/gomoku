# Probe-PUCT 与反事实 Minimax 调优记录

本文记录 2026-08-09 在 CUDA 设备、15×15 棋盘、关闭禁手模式下完成的参数筛选。所有正式对战均让双方分别执黑、执白相同局数；最终比较至少16局，Minimax 基线复赛使用32局。中间4局实验只用于淘汰方向，不作为稳定胜率结论。

## 1. 最终结论

最终推荐的实际对弈策略是反事实渐进 Minimax：

```yaml
search:
  depth: 3
  topk_by_height: [8, 3, 1, 1, 1, 1, 1, 1]
  candidate_radius: 2
  candidate_pooling: true
  counterfactual_priority: true
  counterfactual_priority_length: 8
  expert_mode: false
  random_tiebreak: true
```

最终保留的 Probe-PUCT 平衡配置是：

```yaml
puct:
  simulations: 96
  c_puct: 1.5
  add_one_to_parent_visits: true
  parent_visit_exponent: 0.5
  q_to_win_rate: true
  q_win_rate_coefficient: 3.0
  potential_scale: 30000
  value_mode: absolute
  prior_temperature: 1.0
  prior_pseudocount: 0.5
  reply_prior_pseudocount: 2.0
  terminal_prior_pseudocount: 4.0
  leaf_batch_size: 16
  virtual_visit: 1
  virtual_loss: 0.05
  reply_probe_topk: 2
  reply_probe_width: 8
  reply_probe_root_only: true
  max_actions: 24
  candidate_radius: 2
  candidate_pooling: true
```

这里的 `P` 主要由 depth=1 probe 构造：对新节点的全部5×5池化候选计算一步子局面价值，标准化后 softmax。相同结果同时作为 `Q0` 冷启动和叶值 bootstrap。只有根节点静态排名最高的2个动作各检查最多8个回复，用修正后的 `Q0` 重新计算先验；它不是完整 depth=2 Minimax。

结论是：

\[
\boxed{\text{当前 Probe-PUCT 明显强于 depth=1 Minimax，但明显弱于反事实 depth=2/3 Minimax。}}
\]

所以 PUCT 作为独立实验/训练搜索器保留，但不替换默认规则对弈策略。

## 2. 最终正式对战

| A | B | 样本 | A胜–B胜 | A得分率 | 说明 |
|---|---|---:|---:|---:|---|
| PUCT balanced | Minimax depth1 `[10,4,1,…]` | 16 | 12–4 | 75.0% | PUCT 带来明确净收益 |
| PUCT balanced | Minimax depth2 `[6,3,1,…]` | 16 | 1–15 | 6.25% | 无法跨过显式反事实回复搜索 |
| PUCT balanced | Minimax depth3 `[8,3,1,…]` | 16 | 2–14 | 12.5% | 推荐 Minimax 明显更强 |
| Minimax depth3 `[8,3,1,…]` | 原默认 depth2 `[10,4,1,…]` | 32 | 18–14 | 56.25% | 与初筛9–7一致 |
| Minimax depth3 `[8,3,1,…]` | depth3 `[10,4,1,…]` | 16 | 8–8 | 50.0% | 加宽没有胜率收益 |

PUCT 对不同 Minimax 的比分不是严格单调（例如1–15和2–14），这是16局样本和随机平局选择带来的正常波动；两组都足以表明它显著弱于反事实 depth≥2，而不是估计精确 Elo。

## 3. Minimax 宽筛过程

第一轮均以原默认 depth2 `[10,4,1,…]` 为对手，每组16局：

| 候选配置 | 候选胜–默认胜–和 | 候选得分率 | 整组耗时 |
|---|---:|---:|---:|
| depth2 `[6,3,1,…]` | 7–9–0 | 43.75% | 20.7s |
| depth2 `[16,6,2,1,…]` | 7–8–1 | 46.88% | 98.3s |
| depth3 `[8,3,1,…]` | 9–7–0 | 56.25% | 92.7s |
| depth3 `[10,4,1,…]` | 9–7–0 | 56.25% | 203.6s |
| depth4 `[10,4,1,…]` | 6–10–0 | 37.50% | 253.2s |

这说明深度增加并不自动提高实际胜率。反事实死亡深度、Top-K保留和随机平局会共同改变搜索路径。`[8,3,1,…]` depth3 在本轮获得与更宽 depth3 相同的胜率，但成本明显更低，随后32局复赛仍以18–14击败原默认，因此成为最终默认。

## 4. PUCT 调优过程

### 4.1 延迟宽筛

动作宽度裁剪前后完成的代表性单局面扫描如下；所有配置均远低于放宽后的120秒硬限制：

| 配置 | simulations | 根 reply probe | 单局面平均 | 单局面最大 | 三项战术测试 |
|---|---:|---:|---:|---:|---:|
| fast | 48 | `1×6` | 约1.2–1.7s | 约2.5s | 3/3 |
| balanced | 96 | `2×8` | 2.456s | 5.205s | 3/3 |
| no-reply | 96 | 关闭 | 约2.3–2.8s | 约4.9s | 3/3 |
| strong | 160 | `2×12` | 约3.4–5.7s | 约9.2s | 3/3 |

最终 balanced 的分阶段两样本延迟：

| 阶段 | 平均 | 最大 | 平均评价局面 | 平均最大树深 |
|---|---:|---:|---:|---:|
| 开局 | 5.014s | 5.205s | 6942 | 4.5 |
| 中局 | 1.902s | 3.168s | 2347 | 2.0 |
| 后局 | 0.452s | 0.453s | 120 | 1.0 |

### 4.2 回传方式

最初使用势增量：

\[
r(s,a)=\sigma(s)[\Phi_B(T(s,a))-\Phi_B(s)].
\]

它可以沿路径望远镜化，但一步 `Q0` 与多步累计回传在冷启动阶段尺度不完全一致。最终改为标准零和绝对值形式：

\[
Q_0(s,a)=\sigma(s)\Phi_B(T(s,a)),
\]

叶值从当前行动方视角给出，回传时仅逐层取反。4局方向实验由全败改善为1–3，因此最终使用 `value_mode: absolute`；增量模式仍保留为可选对照。

### 4.3 被淘汰方向

以下均是4局方向实验，只用于快速淘汰：

| 方向 | 结果（PUCT–推荐Minimax） | 判断 |
|---|---:|---|
| 192次、16动作宽 | 0–4 | 加访问+缩宽无收益 |
| 256次、24动作宽 | 0–4 | 单纯加 simulations 无收益 |
| 192次、8动作窄树（增量回传） | 0–4 | 过度聚焦无收益 |
| 根24动作全部窄二层检查 | 0–4 | 失败不只是漏一步杀 |
| 每节点Top-2 reply probe | 0–4 | 浅层修正不足 |
| 128次、16宽、每节点Top-4 reply | 0–4 | 成本增加仍无收益 |

384次的组合长跑超过70分钟仍未完成七档整体作业且旧程序当时没有增量落盘，因此该批结果作废，不能计入胜率。评估器随后改为每组完成立即写盘并支持 `--resume`。考虑到192/256次已经没有收益，384次也因整场成本过高而停止继续测试。

## 5. 单环境延迟比较

此前的强度对局与本节原始延迟均使用串行叶选择（现在可用
`leaf_batch_size: 1` 或 `balanced_serial` 复现）。叶节点波次并行加入后未重新测试强度，
因此历史胜率不用于声称波次版本的强度变化。

在同一组 6 个局面、96 simulations 上，仅比较单局搜索耗时：

| 叶波次 | 平均延迟 | P95 | 最大延迟 | 相对串行加速 |
|---:|---:|---:|---:|---:|
| 1 | 2.635s | 5.436s | 5.538s | 1.00× |
| 4 | 1.530s | 2.580s | 2.609s | 1.72× |
| 8（当时默认） | 1.264s | 1.998s | 2.004s | 2.08× |

解除 `leaf_batch_size` 与 `max_actions` 的实现绑定后，在同样保持
`max_actions=24` 的另一轮同局面测试中：

| 叶波次 | 平均延迟 | P95 | 最大延迟 | 开局平均评价局面 | 开局平均树深 |
|---:|---:|---:|---:|---:|---:|
| 8 | 1.353s | 2.189s | 2.221s | 6528 | 4.0 |
| 16（新默认） | 1.170s | 1.779s | 1.782s | 5758 | 4.0 |
| 32 | 0.959s | 1.367s | 1.384s | 4216 | 3.0 |

波次16相对8继续降低约13.5%的平均延迟且保持开局平均树深；波次32虽然最快，
但唯一叶数量和树深下降更明显，因此默认采用16。

测试设备为 RTX 3060 Laptop GPU；该结果用于同机相对比较，不代表 5090/A100
集群上的绝对耗时。波次 8 的实际 probe 局面数与串行版接近，但因同波陈旧统计改变了少量路径，
局面数不要求逐项完全一致。

同一批开/中/后期各2个局面：

| 策略 | 平均延迟 | P95 | 最大延迟 |
|---|---:|---:|---:|
| PUCT balanced 96 | 2.456s | 5.110s | 5.205s |
| Minimax depth2 `[6,3,1,…]` | 0.0470s | 0.1247s | 0.1448s |
| Minimax depth2 `[10,4,1,…]` | 0.0360s | 0.0726s | 0.0733s |
| Minimax depth3 `[8,3,1,…]` | 0.0646s | 0.1461s | 0.1532s |
| Minimax depth3 `[10,4,1,…]` | 0.1222s | 0.2775s | 0.2886s |

样本只有6个，且顺序执行会受到CUDA预热影响，所以不应解读0.036s一定快于0.047s；数量级结论可靠：推荐 Minimax 约为0.1秒级，而传统单树 PUCT 是数秒级。

## 6. 可复现命令

```powershell
# PUCT 单局面延迟和战术测试
python -m gomoku.puct_benchmark --profiles balanced --position-samples 2 --skip-match --max-position-seconds 120

# PUCT 与最终 Minimax，黑白各8局
python -m gomoku.search_tournament --pairs "puct:balanced>minimax:cf_narrow_d3" --games-per-color 8 --parallel-games 16

# 最终 Minimax 与旧默认，黑白各16局
python -m gomoku.search_tournament --pairs "minimax:cf_narrow_d3>minimax:cf_default_d2" --games-per-color 16 --parallel-games 16
```

评估程序会在每组完成后立即更新 JSON/Markdown；传入 `--resume --json-output PATH` 可跳过同一路径中已完成的组。
