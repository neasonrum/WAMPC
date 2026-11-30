# 单导航 E2E + CVCI 世界模型：DS 87.94

这是 `full_diffusion_pointquery_nav_cvci_8a100_20261126_v1` 联合训练第 10 轮的完整权重归档。
它从单导航 point-query E2E 第 10 轮初始化，加入未来 BEV token 的 K/V 注意力与通道 sigmoid gate，再联合训练 10 轮。TF++ 始终冻结。

| 指标 | 已完成的 219 条路线 |
| --- | ---: |
| DS | 87.9428395525 |
| SR | 71.2328767123%（156 / 219） |
| RC | 96.4628310502% |

路线 3800 因 CARLA 基础设施故障没有有效分数；该结果不是完整 220 条成绩。原始汇总、219 条记录及队列在 `evaluation/`。
评测使用 CARLA 0.9.15、25 步 DDIM、seed 901、20 Hz 规划和原来的 35 km/h 自车超速制动阈值。

## 权重下载

GitHub Release：
https://github.com/neasonrum/WAMPC/releases/tag/wmmpc-nav-cvci-ds8794-20261130

本分支同时保存代码、配置、固定数据划分和恢复工具；大文件放在 Release 附件。
所有文件 SHA256 和大小见 `manifest.json` / `SHA256SUMS`。

| Release 附件 | 内容 |
| --- | --- |
| `joint_epoch10.pt` | 实际用于 87.94 评测的完整联合权重，包含 planner、adapter / sampler / gate 和最终 WM |
| `latest_resume.pt` | 同一训练结束点的完整续训状态：模型、optimizer、scheduler、8 个 rank 的 RNG、rolling prior 和数据流游标 |
| `navigation_initializer.pt` | 单导航 E2E 初始化权重；原构建函数先加载它，然后由联合权重覆盖 |
| `world_initializer.pt` | 原 BEV 特征监督 WM 的初始化文件；最终联合训练后的 WM 已在 joint checkpoint 内 |
| `tfpp_all_towns_seed1.pth` | 本实验实际使用的冻结 TF++ 全部权重 |
| `frozen_source_snapshot.zip` | 原评测冻结的源文件快照，含 SHA256 可核对的实现 |
| `SHA256SUMS` | 附件校验值 |

`joint_epoch10.pt` 的 SHA256：
`85c366a2fb5f36a226843b0c298ad4278ba51219faf0cbc821b5f51b53fe69d4`。

## 恢复与检查

在本分支仓库根目录执行。使用与 `environment/` 记录兼容的 Python / PyTorch 和 CARLA 依赖环境。

```bash
git submodule update --init third_party/carla_garage
python scripts/nav_cvci_ds8794_release.py download
python scripts/nav_cvci_ds8794_release.py verify
python scripts/nav_cvci_ds8794_release.py prepare --carla-root /absolute/path/to/CARLA_0.9.15
python scripts/nav_cvci_ds8794_release.py smoke --with-backbone
```

下载命令需要 GitHub CLI `gh`；私有仓库使用已有 GitHub 登录授权。
也可在 Release 页面手动下载全部附件到 `ckps/nav_cvci_ds8794/assets/`，然后从 `verify` 开始。
`prepare` 仅重映射初始化文件、输出目录等运行路径，生成 `ckps/nav_cvci_ds8794/runtime/best.pt`；
规划器、adapter 和 WM 的 tensor 值保持不变，原始附件也保持原样。

代码导入前设置：

```bash
export WMMPC_ROOT="$PWD"
export WMMPC_BRIDGE_MODULES="$PWD/releases/nav_cvci_ds8794_20261130/dependencies/bridgedrive_modules"
export WMMPC_CARLA_NAVIGATION_PATH="$PWD/third_party/carla_navigation_0_9_15"
```

CARLA agent 入口为 `method/full_diffusion_pointquery_nav_cvci/fast_agent.py`，
agent config 为上述生成的 `ckps/nav_cvci_ds8794/runtime/best.pt`。
完整仿真仍需要 CARLA 0.9.15、场景依赖和适合当前机器的端口 / GPU 配置。
原服务器训练与评测参数完整保留在本目录的 `config.json` 和 `evaluation/`；其中绝对路径和 LSF job 信息是来源记录。

续训请保留 `latest_resume.pt`：原文件含 optimizer / scheduler 和 8 个 rank 的全部训练状态。
换机器时还需重映射数据集与缓存路径，并保持固定划分；发布包不包含驾驶数据或 CARLA 安装。

## 模型与数据接口

- 几何分支：10 个几何路点，各自为一个 256 维 query。
- 时间分支：6 个 0.5 秒间隔位移，各自为一个 256 维 query；两分支保留独立的内部 self-attention。
- 单导航输入：6 维 command + 当前目标点 XY，共 8 维，编码后分别拼接到两分支 query。
- 未来先验：使用 t-0.25 秒的规划，在真实观测 ego pose 下变换；20 Hz 在线规划对应精确 k-5。
- 未来 K/V：5 张有效预测 BEV 中最多采样 95 个共享 token；两类轨迹各自用独立注意力和逐通道 gate 读取。
- 轨迹 loss 可更新 planner、adapter 和 WM；未来 BEV 特征 loss 只更新 WM。
- 本模型使用原 BEV 特征监督 WM，不是后来的 OCC-only WM。
