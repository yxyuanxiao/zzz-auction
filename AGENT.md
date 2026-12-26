# zzz-auction 维护指南

## 本地验证

在仓库根目录按 [README](README.md) 创建虚拟环境并安装 `requirements.txt`。首次运行还需要 `references/` 下的图鉴、分场统计和视觉资源。`auction/metadata.py` 在导入时就会读取图鉴。

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -X utf8 setup_references.py
& $python -X utf8 -m auction predict examples/round.json
& $python -X utf8 -m unittest discover -s tests
& $python -X utf8 -m unittest discover -s automation -t .
```

已有依赖可用 `setup_references.py --check` 核对。内存紧张时可分别运行 `-m unittest automation.test_reveals` 和 `-m unittest automation.test_skill`，让每个进程单独加载视觉模型。

### 可选的离线复核

安装 Git LFS 后，用 `--replays` 获取 [Wuwang777 的终拍数据](https://github.com/Wuwang777/zzz-auction)和 [caop23 的回放包](https://github.com/caop23/ZenlessZoneZero-Auction)。其中 60 个 ZIP 约 707 MiB。缺少 ZIP 时，相关测试会跳过。导航测试另需[独立截图](https://github.com/LLsetnow/ZenlessZoneZero-Auction-Advisor/tree/f0f5ec643033884713084ba25c49e4d8e6b0a645/docs/screenshots)，可按[版本清单](docs/repositories.json)放到 `references/ZenlessZoneZero-Auction-Advisor/docs/screenshots/`。

部分撞价弹窗和大档加价测试还使用[公开截图](https://github.com/xiangyue9527/zzz-auction-tycoon/tree/a94431ebc349333c0616f14e5caac3e0ca244cce/图片)。将对应版本的图片放入 `references/zzz-auction-tycoon/图片/`。缺少截图时相关测试会跳过。

```powershell
& $python -X utf8 setup_references.py --replays
& $python -X utf8 -m automation.check_replays
& $python -X utf8 -m tools.replay
& $python -X utf8 -m tools.replay --external
```

两个估价脚本分别更新 `reports/replay.json` 和 `reports/external.json`。对照面板时看 `median.mae`，对照手填工具时看 `mean.mae`。还可按需运行 `python -m tools.demo_collection`、`python -m tools.layout_check`、`python -m tools.clue_check` 检查采集、棋盘排布和线索评分。

桌面组件在 `ui/`，离线工具在 `tools/`，独立研究在 `studies/`。从根目录按模块运行。用 `python -m tools.fit_count_prior` 核对公开棋盘遮挡模型，用 `python -m tools.beta_train --check-only --last 26` 只读比较隐藏件数、价值和可信度。

## 改动从哪里开始

四项 AI 预测 Beta 由 `auction/beta.py` 组合，隐藏量复用同批数学采样，优先核对逐局前推误差，再看整局留一。运行 `python -X utf8 -m tools.beta_train` 会读取本机已核验档案并替换该场次的 Beta 模型。测试时用临时文件。未开启采集时只读已训练模型与参考库，旧快照不补写预测。改动预测后，对照启用前后的估价、排名、限价和模拟操作，确保建议不会改变付款。

抢拍收益比较使用 `auction/rush.py`，分红口径见 `auction/dividends.py`。运行 `python -X utf8 -m tools.rush_check --local` 核对本机落拍结算和多加一档试算。赢家账单只在结算时核对费用，禁止当作对手报价或拍前输入。

| 任务 | 入口和验证重点 |
| --- | --- |
| 估价、选卡 | 从 `auction.predict` 跟到 `evidence.py`、`sampling.py` 和 `information.py`。用固定的 `seed` 和 `samples` 对照同一输入的估价、警告和线索排名。 |
| 面板或输入字段 | 统一窗口在 `ui/window.py`，设置和实时通道分别在 `ui/settings.py`、`ui/runner.py`，手填工具在 `panel.py`。对照 `examples/round.json` 和 `automation/session.py`。若字段需要写入记录，检查 `auction/collection.py` 的字段白名单及旧记录回放。 |
| 读屏和操作 | `automation/vision.py` 适配外部视觉库，`skill.py` 判断整类揭示，`session.py` 管理单局状态。先用模拟帧或 [离线回放](automation/README.md#先试离线识别) 验证。升级外部库时复核 [来源版本](docs/repositories.json) 和 `HASHES`。 |

## 容易引入误判的地方

- 桌面入口为 [启动拍卖助手.cmd](启动拍卖助手.cmd)。面板与 `start_collect.py` 共用 `ui/settings.py` 的初始设置和流程编号。交互脚本不读取已保存偏好。保留编号 1 手动匹配、2 全部转币、3 自选物品，避免改变旧设置的含义。
- 金额用竞拍硬币。`room` 是入场费，`spent` 是本人已付的个人线索费、公共线索费和抢拍费之和，不含入场费和终拍价。手填累计投入留空或 JSON 省略 `spent` 时按 0 计算。未知线索留空，明确为零才填 `0`。件均价和每格均价分别按件数、占格数还原，保留显示精度。
- 12×10 棋盘从左上角 `(1, 1)` 起算，末行可留空。虚线格只提供局部证据，不能逐格计件。整盘搜索耗尽预算时保留“待定”，示例排布不能反写为已观测位置。
- 实时模式默认只读，使用数学估价。实验点击需显式开启 `--play` 并给出 `--max-bid`。上限为零只关闭终拍，购卡另受 `--clue-budget` 限制。保留 F8 停止、前台与报价复核、换局清空状态。警告时暂停付款，唯一例外为第 5 轮仅低样本且可区分模拟估值时的终拍策略，见 `auction/bidding.py`。
- 区分点击尝试、界面确认和结算。按 `match_id` 隔离样本，拍前输入只用当时的观测，结算箱值只作标签。测试采集时用临时目录，避免写入真实对局库。
- 提交前检查暂存文件。保留 `local/`、第三方仓库、生成的报告和模型在本机。余额及受余额限制的有效上限仅用于内存中的复核，不写入事件或诊断。复现问题时优先提供最小 JSON 样例，去掉昵称、余额、截图和 OCR 原文。
