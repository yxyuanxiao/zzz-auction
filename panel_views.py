"""Read-only widgets for one observation, session outcomes and archive review."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QComboBox, QLabel

from auction.boards import load_crop
from auction.bidding import next_quote, selected_quantile
from auction.metadata import CLUES
from panel_board import Board
from panel_history import summarize
from panel_widgets import Chart, Page, box, button, label, line, row


def money(n, signed=False):
    if type(n) not in (int, float):
        return "—"
    return f"{n:+,.0f}" if signed else f"{n:,.0f}"


def outcome(end):
    if not end:
        return "未结算"
    return {True: "已中标", False: "未中标"}.get(end.get("won"), "已结算")


def clue_name(key):
    card = CLUES.get(int(key)) if str(key).isdigit() else None
    if not card:
        return str(key)
    return (card["preview"].split("为?")[0].rstrip("。").replace("随机显示", "随机")
            .replace("平均单件价值", "单件均价").replace("所有藏品占格每格", "全箱每格"))


def timeline(snaps):
    last = {s["state"]["round"]: s["result"].get("median") for s in snaps}
    return [(f"R{n}", last.get(n)) for n in range(1, 6)]


class Views:
    """The window owns the data. A page owns only the widgets it builds."""
    def text(self, text, color="ink", size=13, bold=False, wrap=True):
        return label(text, self.c[color], size, bold, wrap=wrap)

    def badge(self, text, color="accent", fill="tint"):
        return label(text, self.c[color], 12, True, fill=self.c[fill])

    def title(self, text):
        return self.text(text, size=15, bold=True, wrap=False)

    def tip(self, text, level="muted"):
        return self.text(text, level, 12)

    def tile(self, title, value, detail, color="ink", *, soft=False):
        root, stack = box("soft" if soft else "card", 11 if soft else 13, 4)
        stack.addWidget(self.text(title, "muted", 13, wrap=False))
        stack.addWidget(self.text(value, color, 21, True, wrap=False))
        stack.addWidget(self.tip(detail))
        return root

    def metrics(self, a, b, soft=False):
        return row((self.tile(*a, soft=soft), 1), (self.tile(*b, soft=soft), 1), gap=9)

    def profit_color(self, n):
        return "muted" if n is None else "good" if n >= 0 else "bad"

    def recent_card(self, page, game):
        end = game.get("settlement") or {}
        last = game["last"]["result"]
        more = button("查看回放", lambda: self.review(game), glyph="right", color=self.c["muted"])
        stack = page.card(self.title("上局回顾"), more)
        stack.addLayout(row(self.tip(game["ts"][5:16].replace("T", "  ")), None,
                            self.tip(outcome(end))))
        stack.addLayout(self.metrics(
            ("拍前估价", money(last.get("median")), "最后一次估价"),
            ("实际箱值", money(end.get("actual")), "净收益  " + money(end.get("net"), True)), True))
        stack.addWidget(self.tip("各轮最后估价  ·  万币"))
        stack.addWidget(Chart(timeline(game["snapshots"]), self.c))

    def archive_page(self):
        page = Page()
        stats = summarize(self.matches)
        n, wins = stats["known"], stats["won"]
        page.stack.addLayout(row(self.title("战绩概览"), None, self.tip(f"最近 {len(self.matches)} 局"),
                                  button("刷新", self.refresh_archive)))
        if not self.matches:
            stack = page.card(self.title("还没有对局记录"))
            stack.addWidget(self.text("在「设置」打开数据采集，完成一局后即可查看估价变化、结算记录和棋盘。", "muted"))
            return page
        p = stats["profit"]
        page.stack.addLayout(self.metrics(
            ("累计净收益", money(p, True), f"有盈亏记录的 {stats['profit_count']} 局", self.profit_color(p)),
            ("中标率", f"{wins/n:.1%}" if n else "—", f"中标 {wins} 局 / 已知 {n} 局")))
        page.stack.addLayout(self.metrics(
            ("拍前平均绝对误差", money(stats["mae"]), f"最后估价对箱值 · {stats['mae_count']} 局"),
            ("已结算", f"{stats['finished']} 局", f"未结算 {len(self.matches)-stats['finished']} 局")))
        trend = stats["trend"]
        if trend:
            stack = page.card(self.title(f"近 {len(trend)} 局盈亏"), self.tip("万币  ·  绿盈红亏"))
            stack.addWidget(Chart(trend, self.c, profit=True))
        stack = page.card(self.title("对局历史"), self.tip("回放可查看棋盘与推断"))
        for i, game in enumerate(self.matches):
            if i:
                stack.addWidget(line())
            end = game["settlement"] or {}
            profit = end.get("net")
            med = game["last"]["result"].get("median")
            stamp = game["ts"][5:16].replace("T", "  ")
            stack.addLayout(row(self.text(stamp, bold=True), self.badge(outcome(end), "muted", "field"),
                                None, self.text(money(profit, True), self.profit_color(profit), 15, True),
                                button("回放", lambda g=game: self.review(g))))
            stack.addWidget(self.tip(f"拍前 {money(med)}     箱值 {money(end.get('actual'))}     "
                                     f"线索 {money(game['last']['state'].get('spent'))}"))
        return page

    def replay_page(self):
        page = Page()
        game = self.replay
        snaps = game["snapshots"]
        end = game["settlement"]
        snap = snaps[self.frame_index]
        page.stack.addLayout(row(button("战绩", self.back, glyph="back", color=self.c["muted"]),
                                  self.title(game["ts"][:16].replace("T", "  ")), None,
                                  self.badge("历史回放" if end else "未结算")))
        if end:
            self.settlement(page, end, game["last"])
        stack = page.card(self.title("拍前估价变化"), self.tip("每轮最后估价  ·  万币"))
        stack.addWidget(Chart(timeline(snaps), self.c))
        selector = QComboBox()
        for i, s in enumerate(snaps):
            selector.addItem(f"{i+1:02d}   第 {s['state']['round']} 轮   {s.get('stage','')}   "
                             f"{str(s.get('ts',''))[11:19]}     {money(s['result'].get('median'))}")
        selector.setCurrentIndex(self.frame_index)
        selector.setFocusPolicy(Qt.ClickFocus)
        selector.activated.connect(self.change_frame)
        stack.addWidget(selector)
        self.snapshot(page, snap, historic=True)
        if end:
            self.final_board(page, end)
        return page

    def settlement(self, page, end, last):
        value, profit = end.get("actual"), end.get("net")
        stack = page.card(self.title("本局结算"), self.badge(outcome(end), "blue", "sky"))
        med = last["result"].get("median")
        diff = money(med-value, True) if med is not None and value else "—"
        stack.addLayout(self.metrics(
            ("实际箱值", money(value), f"估价偏差  {diff}"),
            ("我的净收益", money(profit, True), f"拍前估价  {money(med)}", self.profit_color(profit)), True))

    def final_board(self, page, end):
        b = end.get("settlement_board") or {}
        stack = page.card(self.title("结算棋盘"), self.tip("结算画面识别"))
        if b.get("items"):
            filled = b.get("occupied_cells", "—")
            status = "轮廓完整" if b.get("status") == "complete" else "部分识别"
            stack.addWidget(self.text(f"{status}   ·   占 {filled} 格   ·   已认出 {b.get('identified',0)} 件藏品",
                                      "muted"))
            stack.addWidget(Board(b["items"], dark=self.settings.dark, grid=b.get("grid")))
            for issue in b.get("issues", []):
                stack.addWidget(self.tip(str(issue), "accent"))
        else:
            stack.addWidget(self.text("这局没有可用的结算排布。", "muted"))
        if b.get("image"):
            try:
                raw = load_crop(self.log.parent, b["image"])
                pic = QPixmap()
                if not pic.loadFromData(raw):
                    raise ValueError
            except (OSError, ValueError):
                stack.addWidget(self.tip("结算原图缺失或校验未通过。"))
            else:
                img = QLabel()
                img.setAlignment(Qt.AlignCenter)
                img.setPixmap(pic.scaledToWidth(340, Qt.SmoothTransformation))
                img.hide()
                stack.addWidget(button("展开 / 收起结算原图", lambda: img.setVisible(img.isHidden())))
                stack.addWidget(img)

    def snapshot(self, page, snap, historic=False):
        s, r = snap["state"], snap["result"]
        cap, warnings = r.get("bid_cap"), r.get("warnings") or []
        quantile = selected_quantile(r)
        paused = bool(warnings and not quantile)
        median = money(r.get("median"))
        cap_text = "暂停付款" if paused else "暂不出价" if cap == 0 else money(cap)
        cap_hint = "已扣入场费和线索费"
        cap_label = f"低样本上限  ·  {quantile}" if quantile else "数学出价上限"
        if not historic and self.settings.play and not paused:
            limit = self.settings.max_bid
            cap_hint = f"终拍另限 {money(limit)}" if limit else "自动终拍已关闭"
        band = "均值  " + money(r.get("mean"))
        if all(isinstance(r.get(k), (float, int)) for k in ("low", "high")):
            band = f"区间 {r['low']/10000:.1f} – {r['high']/10000:.1f} 万"
        page.stack.addLayout(self.metrics(
            ("整箱估价  ·  P50", median, band),
            (cap_label, cap_text, cap_hint, "bad" if paused else "accent" if quantile else "good")))
        eff = r.get("effective_samples")
        if warnings:
            for warning in warnings:
                if "有效样本不足" in warning and isinstance(eff, (int,float)) and eff < 40:
                    warning = f"有效样本约 {eff}，低于 40。估价区间可能偏窄，请核对线索。"
                page.stack.addWidget(label(warning, self.c["accent" if quantile else "bad"], 13,
                                           True, wrap=True, fill=self.c["tint" if quantile else "warn"]))
        if snap.get("final"):
            f = snap["final"]
            stack = page.card(self.title("终拍读数"), self.tip("以游戏实时画面为准"))
            stack.addWidget(self.text(f"最高价  {money(f.get('highest'))}      预览价  {money(f.get('preview'))}"))
            price = next_quote(s.get("room"), f)
            if f.get("leading") is True:
                stack.addWidget(self.tip("本次读数显示已领先。", "good"))
            elif price is not None and not paused and cap is not None:
                limit = min(cap, self.settings.max_bid) if self.settings.play and not historic else cap
                if not historic and self.settings.play and not self.settings.max_bid:
                    stack.addWidget(self.tip("设置中已关闭终拍提交。"))
                elif price > limit:
                    stack.addWidget(self.tip(f"下一档 {price:,} 超过上限 {limit:,}，不跟价。", "bad"))
                else:
                    stack.addWidget(self.tip(f"下一档 {price:,} 在上限内，还需核实余额、倒计时与确认按钮。", "accent"))
            if r.get("low_sample_caps"):
                stack.addWidget(line())
                stack.addWidget(self.tip("各分位数扣费后的终拍上限"))
                for key, value in r["low_sample_caps"].items():
                    used = key.upper() == quantile
                    stack.addLayout(row(self.text(key.upper(), "accent" if used else "muted", bold=used),
                                        None, self.text(money(value), bold=used)))
        if r.get("ranking") or snap.get("offers") or snap.get("stage") in ("线索购买","线索拍卖"):
            self.rankings(page, snap, historic)
        mode = r.get("mode") or "数学估价"
        stack = page.card(self.title("估价依据"), self.badge(mode, "blue", "sky"))
        stack.addLayout(row(self.tip("P10 – P90"), None,
                            self.text(f"{money(r.get('low'))}  –  {money(r.get('high'))}", bold=True, wrap=False)))
        stack.addLayout(row(self.tip("平均估价"), None, self.text(money(r.get("mean")))))
        stack.addLayout(row(self.tip("入场费  /  已付线索费"), None,
                            self.text(f"{money(s.get('room'))}  /  {money(s.get('spent'))}")))
        if eff is not None:
            stack.addLayout(row(self.tip("加权有效样本"), None,
                                self.text(f"约 {eff:,}", "bad" if eff < 40 else "ink", bold=True)))
            stack.addWidget(self.tip("有效样本衡量模拟权重有多集中。数值越小，估价越容易受少数样本影响，仍可能有许多种排布。"))
        if r.get("candidates"):
            values = r["candidates"]
            stack.addWidget(self.tip("候选总价  " + "、".join(money(n) for n in values[:6])
                                      + (f" 等 {len(values)} 种" if len(values)>6 else "")))
        stack.addWidget(line())
        if quantile:
            note = f"本次按 {quantile} 扣除入场费和已付线索费，再向下取到可出价档位。每次只核对下一档，不直接按上限报价。"
        elif paused:
            note = "该快照暂停付款。低样本策略只适用于终拍，模拟估值完全相同或还有其他警告时仍会暂停。"
        else:
            note = "常规上限取 P25，扣除入场费和已付线索费，再向下取到可出价档位。低于起拍价时上限为 0。"
        stack.addWidget(self.tip(note))
        items, partial = s.get("items") or [], s.get("partial") or []
        pack = r.get("packing") or {}
        stack = page.card(self.title("拍前已知棋盘"), self.tip(f"{len(items)} 件轮廓  ·  {len(partial)} 个局部格"))
        stack.addWidget(Board(items, partial, dark=self.settings.dark))
        stack.addWidget(self.tip("悬停查看单件信息。局部格可能属于同一件物品，底部不一定摆满。"))
        if "feasible" in pack:
            stack.addWidget(line())
            stack.addWidget(self.text(f"可摆 {pack['feasible']:,} 组     排除 {pack.get('rejected',0):,} 组"
                                      f"     待定 {pack.get('unknown',0):,} 组", bold=True))
            stack.addWidget(self.tip("待定表示在搜索预算内还没验证完，仍保留这种可能。"))
        if r.get("layout"):
            sample = Board(items, partial, layout=r["layout"], dark=self.settings.dark)
            if sample.example is not None:
                sample.hide()
                stack.addWidget(button("展开 / 收起可行排布示例（推测）", lambda: sample.setVisible(sample.isHidden())))
                stack.addWidget(sample)
        known = [(clue_name(k), str(v)) for k,v in (s.get("known") or {}).items() if str(k).isdigit()]
        for scope, facts in (s.get("group_facts") or {}).items():
            for kind, val in facts.items():
                key = {"area":"占格", "count":"件数", "avg":"单件均价", "per_cell":"每格均价","total":"总价"}
                known.append((f"{scope} · {key.get(kind, kind)}",str(val)))
        if known:
            stack = page.card(self.title("已知线索"), self.tip(f"{len(known)} 条数值"))
            for key, value in known:
                stack.addLayout(row((self.text(key, "muted"), 1), self.text(value, bold=True, wrap=False)))
        if r.get("deductions"):
            stack = page.card(self.title("约束推断"), self.tip(r.get("engine", "")))
            for i, detail in enumerate(r["deductions"]):
                if i:
                    stack.addWidget(line())
                stack.addWidget(self.text(detail))

    def rankings(self, page, snap, historic):
        r = snap["result"]
        ranking = r.get("ranking") or []
        title = "历史线索评分" if historic else "线索优先级"
        stack = page.card(self.title(title), self.tip("评分 = 预计误差减少 − 成本"))
        offers = {o["id"]:o for o in snap.get("offers",[]) if o.get("id")}
        if not ranking:
            stack.addWidget(self.text("当前没有可比较的线索。", "muted"))
        for i, card in enumerate(ranking):
            if i:
                stack.addWidget(line())
            offer = offers.get(card["id"], {})
            slot, score = offer.get("slot"), card.get("score", 0)
            repeat = card.get("redundant")
            valid = not repeat and score > 0
            tag = self.badge(f"{slot} 号" if slot else f"#{i+1}", "good" if valid else "muted",
                             "mild" if valid else "field")
            name = (card.get("text") or clue_name(card["id"])).rstrip("。")
            tone = "good" if valid else "muted"
            stack.addLayout(row(tag, (self.text(name, bold=True), 1),
                                self.text("重复" if repeat else money(score, True), tone, 14, True, False)))
            extra = card.get("reason") if repeat else f"预计减少 {money(card.get('gain'))}    成本 {money(card.get('cost'))}"
            stack.addWidget(self.tip(extra or "已知信息可以推出，跳过。"))
        if ranking:
            stack.addWidget(self.tip("按评分从高到低比较，实际购买还需核对报价、预算和付款条件。"))
