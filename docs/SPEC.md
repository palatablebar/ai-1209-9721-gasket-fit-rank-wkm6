# 接口与数据契约规范（`gasket_fit_rank`）

## 1. 核心数据模型

### 1.1 幕墙胶条选配候选 (`GasketCandidate`)
- `query_id: str` — 幕墙分区与风压选配查询标识
- `profile_id: str` — 三元乙丙胶条截面型号编码
- `event_ts_ms: int` — 选配采样时间戳（毫秒）
- `shore_hardness: float` — 邵氏硬度（Shore A，有效范围 `[20.0, 95.0]`）
- `compression_set_pct: float` — 压缩永久变形率（% 有效范围 `[0.0, 90.0]`）
- `wind_load_kpa: float` — 设计抗风压载荷（kPa，有效范围 `[0.0, 15.0]`）
- `uv_aging_margin: float` — 耐臭氧/紫外老化余量评分（有效范围 `[0.0, 100.0]`）
- `fit_relevance: float` — 历史选配匹配度标签（`>= 0.0`）
- `is_padding: bool` — 微批定长补齐槽位标志（填充槽位权重掩码为 `0.0`）

### 1.2 策略版本与检查点 (`GasketPolicyRecord` / `CheckpointRecord`)
- `version_id: str` — 规则版本标识（如 `v1.0.0`）
- `revision: int` — 单调递增乐观锁修订号
- `weights: tuple[float, float, float, float]` — 4 维排序权重
- `frozen: bool` — 策略回滚或撤回触发的冻结标记

## 2. 数值与窗口不变性要求

1. **时间窗边界**：仅接纳满足 `window_start_ms - late_grace_ms <= event_ts_ms <= window_end_ms` 的样本；未来时间窗与超期迟到样本按类别剔除并记录拒绝明细。
2. **哨兵与零方差保护**：`NaN`、`Inf` 及常见传感缺失哨兵（`-9999.0`、`-999.0`、`-1e9`）在归一化前被隔离；常量特征通道使用最小尺度下界 `min_scale_floor` 避免除零。
3. **五态数值等价**：对于同一有效选配查询集，逐条（`batch_size=1`）、微批（`batch_size=k`）、整批（`batch_size=N`）、查询/候选随机乱序以及多物理分片归并后的最终权重与平均损失必须严格一致。
4. **平移稳健性**：特征矩统计与得分指数归一化均采用锚点/峰值平移，确保大基线偏移或极端得分不出现有效位丢失与上溢。

## 3. HTTP API 规范

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 服务存活与 SQLite WAL 连通探针 |
| `GET` | `/routes` | 列出全部已注册 API 路由 |
| `GET` | `/api/v1/gasket/state` | 查询当前活跃规则版本、权重向量、步数与冻结检查点统计 |
| `POST` | `/api/v1/gasket/batches` | 提交幕墙胶条选配批次，执行清洗、树归约、累积、门控与幂等落库 |
| `POST` | `/api/v1/gasket/policies/rollback` | 回滚选配规则至指定历史版本并冻结受影响批次与检查点（支持乐观锁 `expected_revision`） |
| `GET` | `/api/v1/gasket/audit` | 查询对账审计日志、版本切换与迟到撤回记录 |

## 4. CLI 规范

- `python3 -m gasket_fit_rank.cli demo`：运行端到端示范批次并打印结构化 JSON 诊断摘要。
- `python3 -m gasket_fit_rank.cli bench --items 1500 --batch-size 50`：运行线性耗时、P95 延迟与 `tracemalloc` 峰值内存基准。
- `python3 -m gasket_fit_rank.cli fault-replay`（别名 `fuzz`）：运行五态等价对拍及异常场景故障回放。
- `python3 -m gasket_fit_rank.cli serve --host 0.0.0.0 --port 8000`：启动 HTTP API 服务。
