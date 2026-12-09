> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 高强耐候幕墙胶条选配重排等价与微批梯度累积 (`gasket_fit_rank`)

面向建筑幕墙三元乙丙（EPDM）密封胶条截面选配场景的纯 Python 3.11 标准库排序权重训练与版本治理引擎。系统围绕幕墙抗风压等级、邵氏硬度（Shore A）、压缩永久变形率、槽口配合余量与耐臭氧/紫外老化余量四维特征，提供乱序微批等价归约、微批梯度累积、气象老化漂移门控及 SQLite WAL 检查点回滚能力。

## 目录结构

- `src/gasket_fit_rank/curtain_req_in/`：幕墙风压选配查询批次接入、时间窗边界校验与定长微批切分（含填充槽位标记）
- `src/gasket_fit_rank/shore_pad_filter/`：邵氏硬度与压缩变形指标归一化、缺失哨兵/非有限值隔离及填充槽位零掩码
- `src/gasket_fit_rank/profile_tree_red/`：跨截面分片与微批的规范键排序成对二叉树确定性归约
- `src/gasket_fit_rank/seal_weight_accum/`：列表级平稳归一化排序梯度累积、L2 范数裁剪与分版本学习率衰减
- `src/gasket_fit_rank/weather_drift_gate/`：耐候老化漂移隔离、高压/高硬度长尾样本保真与排序权重发布门控（借用样本臭氧脆化仅隔离、不计入本槽隔离率）
- `src/gasket_fit_rank/slot_share_registry/`：异形槽口跨槽口共享组系统裁定、确定性借样、来源标记、槽口预警状态机与本槽口单飞重试锁
- `src/gasket_fit_rank/gasket_ckpt_wal/`：SQLite WAL 选配规则版本账本、检查点快照、幂等提交与乐观锁回滚/撤回
- `src/gasket_fit_rank/seal_reconcile_log/`：批前后守恒对账摘要、流水线编排与可观测审计日志
- `src/gasket_fit_rank/gasket_bench_cli/`：五态等价对拍验证器（逐条/微批/整批/乱序/分片）、故障回放与线性 `tracemalloc` 基准
- `src/gasket_fit_rank/cli.py`：CLI 入口（`demo` / `bench` / `fault-replay` / `fuzz` / `serve`）
- `src/gasket_fit_rank/http_api.py`：基于 `ThreadingHTTPServer` 的 HTTP 服务与直接分发路由

## 快速启动

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行主链路演示
PYTHONPATH=src python3 -m gasket_fit_rank.cli demo

# 运行线性基准测试
PYTHONPATH=src python3 -m gasket_fit_rank.cli bench --items 1500 --batch-size 50

# 运行千件资源守卫（共享路径对比原路径的耗时/内存/线性度预算）
PYTHONPATH=src python3 -m gasket_fit_rank.cli guard --items 1000 --batch-size 50

# 运行五态等价与异常故障回放
PYTHONPATH=src python3 -m gasket_fit_rank.cli fault-replay

# 启动 HTTP API（默认 0.0.0.0:8000，Docker Compose 映射宿主机 18410）
PYTHONPATH=src python3 -m gasket_fit_rank.cli serve --host 0.0.0.0 --port 8000
```

## 容器部署

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18410/healthz
```
