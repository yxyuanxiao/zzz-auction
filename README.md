# zzz-auction · 绝区零 3.4 拍卖大亨

根据拍前可见的藏品、占格和线索，估算整箱价值，比较下一张线索能减少多少估价误差。可以在桌面面板手填数据、从 JSON 复核一局，或在 Windows 上读屏并回看一局内的估价变化。

**默认由玩家操作，程序只给建议。** 面板和实时模式都用数学估价，读屏另用本地视觉模型。无需训练即可运行。项目为非官方工具，估价有误差，使用前请了解游戏规则。

| 想做什么 | 从哪里开始 |
| --- | --- |
| 不开游戏，试算一局 | [安装并运行示例](#安装并运行示例) |
| 手填数据或回看最近一局 | [启动估价面板.cmd](启动估价面板.cmd) |
| 读屏、实时看建议、保存对局 | [数学打局与采集.cmd](数学打局与采集.cmd) · [读屏说明](automation/README.md) |
| 从本机已有对局重新生成样本 | [整理采集数据.cmd](整理采集数据.cmd) |
| 了解估价方法与误差 | [数学估价怎么读](#数学估价怎么读) · [回放验证](#回放验证) |

## 安装并运行示例

以下命令适用于 Windows PowerShell。准备好 Git、64 位 Python 和随 Python 安装的 Tcl/Tk。开发环境使用 Python 3.9.13，依赖版本见 [requirements.txt](requirements.txt)。请在同一个 PowerShell 窗口中依次执行。

```powershell
git clone https://github.com/yxyuanxiao/zzz-auction.git
Set-Location zzz-auction
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
```

图鉴、分场统计和视觉模型来自[四个第三方项目](#数据来源与许可)，需要单独下载。首次运行时，[准备脚本](setup_references.py) 根据[版本清单](docs/repositories.json) 在 `references/` 中获取对应版本。**即使只用命令行或手填面板，也需要先准备图鉴。**

```powershell
& $python -X utf8 setup_references.py
& $python -X utf8 setup_references.py --check
& $python -X utf8 -m auction predict examples/round.json
```

最后一条命令读取[新贵场第 2 回合示例](examples/round.json)，输出 JSON。查看 `ranking`，排在首位的应是 `8002`（全箱每格均价）。已知 `8206`（Z 级藏品件数）为 0，因此再问 `8305`（Z 级藏品总价值）不会增加信息。这个例子无需启动游戏，也不会写入实战记录。

后续命令都从项目根目录执行。重新打开 PowerShell 时，先设置 `$python = ".\.venv\Scripts\python.exe"`。双击启动脚本会直接使用这个虚拟环境。

## 手填线索与命令行

打开面板，切换到「手填线索」。金额填写游戏内原始币数，未知留空，确认没有才填 0。每件藏品只录一次，只有录齐了某个品类或品质的全部藏品才勾选完整揭示。点击估价后，在「推断明细」里检查数量、金额与位置约束。

也可以复制 [examples/round.json](examples/round.json) 来修改。用下面的命令按关键词查找线索编号。

```powershell
& $python -X utf8 -m auction clues 总价值
```

| 字段 | 含义 |
| --- | --- |
| `room`、`agent` | 入场费和代理人。大众场（面板显示为免费场）`0`，新贵场 `50000`，富豪场 `100000`。默认新贵场、叶瞬光。 |
| `round`、`spent` | 回合 1 到 5，5 为终拍。`spent` 只计已付线索费，不含入场费。 |
| `known` | 已知线索，键为字符串形式的编号。`cells` 是精确占格数，`min_cells` 是占格下界。 |
| `items` | 各件藏品的已知属性。`q` 为品质，`cat` 为品类，`w/h` 为宽高，`price` 为单价。左上角坐标 `x/y` 从 1 开始，分别表示列和行。 |
| `options`、`costs` | 本轮实际可选的线索编号列表，以及按编号给出的价格。 |
| `group_facts` | 额外的分组条件，对应面板下拉框末尾的「补充」项。`avg` 为单件均价，`per_cell` 为每格均价。 |

例如，同组 2 件音像文件共占 3 格，每格均价 41,000，程序可推出总价 123,000、单件均价 61,500。再购买这两个数值的线索会被标记为重复。可在输入 JSON 中加入下面的字段。

```json
{
  "group_facts": {
    "音像文件": {"area": 3, "count": 2, "per_cell": 41000}
  }
}
```

## 手动打局与读屏

实时模式适用于简体中文 Windows 原生客户端，窗口或无边框模式，客户区至少 1280 × 720，比例 16∶9。支持叶瞬光的新贵场、富豪场。手填面板还支持大众场和其他角色。

1. 打开「启动估价面板」，保留默认的「自动记录」页，选择「最新记录」。
2. 打开「数学打局与采集」，依次选择 **1 手动 → 2 保存 → 场次 → 局数**。直接回车默认手动打新贵场 1 局并保存。局数填 0 可连续采集，按 **F8** 停止。
3. 自行选择场次和叶瞬光，匹配并准备。可以切换前台，请勿最小化游戏。看到「记录中」后，面板会更新估价和线索排序。排序序号表示推荐顺序，请按名称对照游戏卡牌。
4. 在结算页停留几秒，等待结算配对。用面板「查看」下拉框回看最近一局各个时点的估价，点击「回到最新」恢复跟随。连局时仍需手动回到大厅并匹配。

如果只想看控制台建议，运行 `& $python -X utf8 -m automation --no-record`。该模式不保存对局，面板不会收到本局更新。[读屏说明](automation/README.md) 还介绍了离线识别、前台截图、识别条件和长时间采集。

> **实验性自动操作可能花费游戏内竞拍硬币。** 只有显式选择自动操作或传入 `--play` 才会点击。终拍上限设为 0 仅关闭终拍提交，个人线索预算仍默认每局 12,000 币。自动操作要求游戏保持前台，界面遮挡、瞬时变价和识别错误都可能导致误购。请先阅读[操作范围和限制](automation/README.md#实验性点击)。

## 数学估价怎么读

面板显示的**箱值**以样本均值 `mean` 为主，控制台实时状态显示中位数 `median`。`low` 和 `high` 是估计分布的第 10 和第 90 百分位，实际覆盖率可能低于 80%。

**出价上限** `bid_cap` 按第 25 百分位减去入场费和已付线索费，再向下对齐合法档位。有效样本不足时会给出警告并将上限置零。这条预算规则无法保证盈利。

**线索排序**使用同一批样本。程序模拟每张卡可能给出的答案，估计中位数预测的绝对误差能减少多少，记为 `gain`。扣除卡价 `cost` 得到 `score`，按分数从高到低排序。分数衡量估价改善，实际盈亏还取决于成交价等因素。

查看**可行排布**时，请区分已定位物品与示例位置。棋盘容量为 12 × 10，模型假设从左上逐行紧排，末行可不满。例如 103 格占前 8 行和第 9 行的前 7 格。示例排布只能证明在几何上放得下。

### 从均价反推件数和格数

[均价计算](auction/averages.py) 枚举分母，用两位小数的显示值和图鉴价格步长筛选总价。单件均价按件数计算，每格均价按格数计算。恰好半分且四舍五入与取偶结果不同时，保留两种可能。随后再用[分组约束](auction/domains.py)、已见物品和盘面范围排除冲突。

| 已知条件 | 仍可能成立的组合 |
| --- | --- |
| 工业物资每件均价 26,091.67，全箱共 18 件 | 6 件共 156,550，12 件共 313,100，或 18 件共 469,650 |
| 全箱每格均价 35,278.57，已见物品最远到第 102 格 | 105 格共 3,704,250，或 112 格共 3,951,200 |
| 同一每格均价，又看到第 106 格有物品 | 仅剩 112 格，箱值 3,951,200 |

[整盘搜索](auction/packing.py) 会检查已定位藏品和未定位矩形能否同时放入候选盘面。常规采样中，同一组形状最多搜索 180 个节点，每批最多 24,000 个。超出预算的组合列为「待定」。程序根据搜索覆盖率和有效样本量调整[采样](auction/sampling.py)权重，估价与[选卡](auction/information.py)共用同一分布。

## 回放验证

下表为开发期间两批公开回放的历史结果，场次与代理人均为富豪场、叶瞬光。均值估价的平均绝对误差以万竞拍硬币计，越小越好。

| 拍前取数时点 | 局数 | 第二版误差 | 第三版误差 | 第三版 P10–P90 覆盖 | 第三版有效样本不足 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首个终拍帧 | 78 | 125.63 | 117.02 | 52/78 | 17/78 |
| 第 2 至 4 回合 | 58 | 148.53 | 143.77 | 36/58 | 14/58 |

两批数据均在开发中查看过。第二批误差改善的 95% 配对区间包含零，首批区间覆盖从 55 局降到 52 局。上述结果不能直接外推到新贵场、其他角色或实时读屏。

另有 1,139 张已知有解棋盘的遮挡检查，每张测试四种遮挡程度，单次搜索预算 600 个节点。共 4,527 次找到有效解、29 次待定，没有错误摆法或误判无解。测试保留了被遮物品的宽高，只检查排布可行性。

详见[早期版本对照](docs/数学版验证.md)、[第一版基准](reports/v1/)、[第二版基准](reports/v2/)和[算法与实战数据调研](docs/算法调研.md)。

## 本机记录与隐私

采集器只在本机保存结构化对局事件，不上传记录，不保存实战截图、昵称、余额或 OCR 全文。自动采集时无需在手填页重复记录。`local/` 默认由 Git 忽略，提交问题反馈前仍请检查日志，删除个人数据。

| 本地路径 | 内容 |
| --- | --- |
| `local/matches.jsonl` | 按局号追加的拍前快照、候选线索、操作、确认、结算和停止原因 |
| `local/collector_status.json` | 面板读取的采集器状态 |
| `local/dataset/samples.jsonl` | 每局每回合最后一个有效拍前快照，箱值标签为 `label.box_value` |
| `local/dataset/decisions.jsonl` | 选卡前的观察、候选集、操作尝试与后续确认，缺少确认时保留空值 |
| `local/dataset/quality.jsonl`、`summary.json` | 逐局警告、排除原因和按场次与角色汇总的统计 |

采集结束后自动整理，也可执行 `& $python -X utf8 -m auction dataset` 重新生成。未结算、序号缺失、场次或角色混杂、箱值冲突、回合倒退的对局不进入有效样本。分析时请按局号划分训练集和测试集，避免把点击后才知道的答案或结算信息混入拍前输入。

## 测试与复核

[数学核心](auction/)和[面板](panel.py)的测试在 [tests/](tests/)，读屏与操作逻辑的测试在 [automation/](automation/)。修改代码前可查阅[维护指南](AGENT.md)。安装核心依赖后即可运行单元测试，无需启动游戏。缺少公开回放时，依赖对应 ZIP 的测试会跳过。

```powershell
& $python -X utf8 -m unittest discover -s tests
& $python -X utf8 -m unittest discover -s automation -t .
```

如需完整回放，先安装 Git LFS。`--replays` 额外获取 [Wuwang777 的终拍数据](https://github.com/Wuwang777/zzz-auction) 和 [caop23 的回放包](https://github.com/caop23/ZenlessZoneZero-Auction)，其中 60 个 ZIP 共约 707 MiB。获取后可重跑测试，或按需运行下面的离线脚本。脚本会更新 `reports/` 下对应的输出。

```powershell
& $python -X utf8 setup_references.py --replays
& $python -X utf8 -m automation.check_replays
& $python -X utf8 demo_collection.py
& $python -X utf8 layout_check.py
& $python -X utf8 replay.py
& $python -X utf8 replay.py --external
& $python -X utf8 clue_check.py
```

以上命令均不训练估价网络。实验性的[残差模型](auction/neural.py)保留为离线研究接口，通过 `predict --ai` 可额外查看可用模型给出的参考值，不影响数学估价、出价上限与线索排序。

## 数据来源与许可

本项目原创代码采用 [MIT 许可证](LICENSE)。以下第三方代码、数据、模型和游戏素材由各自权利人保留相应权利，不随本仓库分发。请按各自的授权范围使用。

| 来源 | 本项目使用的内容 |
| --- | --- |
| [Nerou2/auction-price-solver](https://github.com/Nerou2/auction-price-solver/tree/06f729ce0f24a28b5867949737fe49e2df873a78) | 3.4 图鉴、线索、角色信息和读屏模型。读屏时会校验并加载其 Python 视觉模块。 |
| [traveling-entropy/bidding-guestimate](https://github.com/traveling-entropy/bidding-guestimate/tree/aa6a1e1f8464b24f5f9c889bf47a431665014c9c) | 图鉴与物品相对频率。 |
| [JD-SkQ/auction-tycoon-mumu](https://github.com/JD-SkQ/auction-tycoon-mumu/blob/3b5254519f43c819a90d3210a187553e78b57317/data/README.md) | 大众场、新贵场的匿名对局。按品质完整性等条件筛选后计算频率。数据采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，限非商业使用并须署名。 |
| [LLsetnow/ZZZ-Auction-Sim](https://github.com/LLsetnow/ZZZ-Auction-Sim/tree/2621458e60dea962b81f56ac6e91e303cb6f4a81) | 富豪场对局统计。 |

如提示缺少 `auction-data-3.4.json` 或视觉库版本不匹配，先执行 `& $python -X utf8 setup_references.py --check` 核对版本。图鉴和视觉模块需要配套更新，请勿跳过[视觉资源校验](automation/vision.py)。
