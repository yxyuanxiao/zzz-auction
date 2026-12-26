"""Read-only widgets for one observation, session outcomes and archive review."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QComboBox, QLabel

from auction.boards import load_crop
from auction.beta import board_note
from auction.dividends import received
from auction.bidding import DEFAULT_NORMAL_BID, NORMAL_BID_FIELDS, NORMAL_BIDS, next_quote, selected_quantile
from auction.metadata import CLUES
from auction.receipts import verified_bid
from auction.rush import VERDICTS
from auction.tail_signal import note as tail_note
from ui.board import Board
from ui.distribution import add_distribution
from ui.history import calibrated_interval, calibration_note, summarize
from ui.widgets import Chart, Page, box, button, label, line, row


def money(n, signed=False):
    if type(n) not in (int, float):
        return "—"
    return f"{n:+,.0f}" if signed else f"{n:,.0f}"


def rival_figure(rival):
    if rival.get("rival_bid") is None and rival.get("rival_floor"):
        return "≥ " + money(rival["rival_floor"])
    return money(rival.get("rival_bid"))


def terminal_note(ref):
    if not isinstance(ref, dict) or type(ref.get("estimate")) is not int:
        return ""
    return (f"终拍整箱参考 {money(ref['estimate'])}  ·  "
            f"第 {ref.get('last_round')} 轮后，{ref.get('consistent')}/{ref.get('support')} 局"
            f"{ref.get('direction', '')}  ·  不参与出价")


def percent(n):
    return f"{n:.0%}" if type(n) in (int, float) and 0 <= n <= 1 else "—"


def cnn_lines(data):
    detail = board_note(data)
    if not detail:
        return '', '', ''
    board = data['board_cnn']
    active = board.get('used') or []
    amount = board.get('threshold')
    threshold = f"{amount//10000} 万" if type(amount) is int and amount % 10000 == 0 else money(amount)
    rates = (f"至少 1 件隐藏 Z  {percent(board.get('p_z'))}  ·  "
             f"隐藏价值 ≥ {threshold}  {percent(board.get('p_high'))}")
    labels = {'count':'件数', 'cells':'占格', 'A':'A', 'S':'S', 'Z':'Z', 'value':'价值',
              'p_z':'隐藏 Z 概率', 'p_high':'高价值概率'}
    applied = '、'.join(v for k,v in labels.items() if k in active)
    source = {'specialist': '件数来自专用 CNN 和本机残差校正。', 'joint': '件数来自多任务 CNN 和本机残差校正。'}
    tip = (f"{detail}\n{rates}\n"
           "只列出 A、S、Z 的预计隐藏件数。空余格指箱内没有藏品的格子。"
           "概率统计所有相容模拟，可能与单个代表组合不同。\n"
           + source.get(board.get('count_source'), '')
           + (f"CNN 参与校正{applied}。其余项目保留原估计。" if applied else "本轮沿用数学估计。")
           + "仅供参考，不参与出价。")
    return detail, rates, tip


def value_rows(data):
    """Name each disjoint group once. Comparisons with earlier models live in the tooltip."""
    count, value = data.get('hidden_count', {}), data.get('hidden_value', {})
    n = count.get('estimate')
    exact = count.get('status') == 'exact'
    qty = ('件数未知' if n is None else ('已确认 ' if exact else '预计 ') + money(n) + ' 件')
    if value.get('math_warning'):
        qty += ' · 请核对'

    def amount(v, fixed=False):
        return ('≈ ' if not fixed and type(v) is int else '') + money(v)

    tips = ['隐藏藏品指实线轮廓外的物品。右侧为这些物品的合计价值，整箱 P50 已包含它们。']
    for title, head, unit in (('件数', count, ' 件'), ('价值', value, '')):
        reason = head.get('reason', '')
        if head.get('status') == 'exact' or head.get('estimate') is None:
            tips.append(f"{title}  {reason or '暂无可靠读数'}")
            continue
        if head.get('math_warning'):
            reason = '估价有警告，仅用数学估计'
        info = [reason] if reason else []
        if head.get('base') is not None:
            info.append('数学初估 ' + money(head['base']) + unit)
        if 'before_cnn' in head:
            info.append('CNN 校正前 ' + money(head['before_cnn']) + unit)
        if head.get('low') is not None and head.get('high') is not None:
            info.append(f"模拟 P10–P90  {money(head['low'])}–{money(head['high'])}{unit}")
        tips.append(title + '  ' + '。'.join(info))
    hidden = ('隐藏藏品', qty, amount(value.get('estimate'), value.get('status') == 'exact'),
              '\n'.join(tips))
    split = data.get('breakdown')
    if not split:
        return [hidden]
    priced = split.get('priced_count')
    rest = split.get('unpriced_count')
    known = ('已见 · 已定价', money(priced) + ' 件', money(split.get('priced_value')),
             '已读到单价或能由图鉴和线索唯一确定单价的实线藏品。这里只合计这些已确定的价格。')
    unknown = ('已见 · 未定价', money(rest) + ' 件', amount(split.get('unpriced_value'), not rest),
               '已有实线轮廓，单价仍不确定。取模拟中这部分合计价值的中位数。无法可靠拆分时显示横线。')
    note = '整箱已锁价' if split.get('locked') else '分别估算，仅供对照'
    total = ('分项合计', note if split.get('total') is not None else '暂无法可靠合计',
             amount(split.get('total'), split.get('locked')),
             '已定价合计 + 已见未定价估值 + 隐藏估值。各项分别估算，合计可能与整箱 P50 不同。'
             '两者无需相加，分项合计不参与出价。')
    return [known, unknown, hidden, total]


def compact_values(data):
    rows = value_rows(data)
    if len(rows) == 1:
        _, qty, value, tip = rows[0]
        return [(f"AI Beta   隐藏 {qty} · P50 已含", value, tip)]
    return [(f"{name}   {qty}", value, tip) for name, qty, value, tip in rows[:-1]] + [
        ("分项合计  ·  无需加到 P50", rows[-1][2], rows[-1][3])]


def outcome(end):
    if not end:
        return "未结算"
    if end.get("receipt_issue"):
        return "箱值未核实"
    return {True: "已中标", False: "未中标"}.get(end.get("won"), "已结算")


def bid_summary(price):
    return "本人最高确认出价  " + (money(price) if price else "未读到")


def bid_mode_summary(settings):
    stop = f"低于 {settings.final_stop_seconds} 秒停"
    if settings.final_bid_mode == "minimum":
        return f"优先最低出价  ·  剩余 {settings.minimum_bid_seconds} 秒起，{stop}"
    return f"逐档加价  ·  {stop}"


def public_bid_summary(settings):
    if not settings.public_bid_cap:
        return "关闭"
    return f"{money(settings.public_bid_cap)} / 张  ·  低于 {settings.public_stop_seconds} 秒停"


def bid_cap_label(result, low_quantile):
    if low_quantile:
        return f"低样本上限  ·  {low_quantile}"
    # Older snapshots always used P25, regardless of today's preferences.
    normal = result.get("normal_bid", DEFAULT_NORMAL_BID)
    if result.get("warnings") or normal not in NORMAL_BIDS:
        return "数学上限"
    return f"数学上限  ·  {normal.upper()}"


def estimate_band(result):
    if result.get("mode") == "算术锁价":
        return "算术锁价"
    if not all(isinstance(result.get(k), (float, int)) for k in ("low", "high")):
        return "均值  " + money(result.get("mean"))
    interval = calibrated_interval(result)
    bounds = interval or result
    name = "校准" if interval else "模拟"
    return f"{name} {bounds['low']/10000:.1f} – {bounds['high']/10000:.1f} 万"


def warning_lines(result):
    eff = result.get("effective_samples")
    for warning in result.get("warnings") or ():
        if "有效样本不足" in warning and isinstance(eff, (int,float)) and eff < 40:
            warning = f"有效样本约 {eff}，低于 40。估价区间可能偏窄，请核对线索。"
        yield warning


def final_hint(snap, settings=None):
    final, result = snap.get("final") or {}, snap["result"]
    if final.get("leading") is True:
        return "本次读数显示已领先。", "good"
    if final.get("left") == 0:
        return "出价次数已用完。", "muted"
    price = next_quote(snap["state"].get("room"), final)
    limit = result.get("bid_cap")
    if price is None or limit is None or (result.get("warnings") and not selected_quantile(result)):
        return
    if settings and settings.play:
        if not settings.max_bid:
            return "设置中已关闭终拍提交。", "muted"
        limit = min(limit, settings.max_bid)
    if price > limit:
        return f"下一档 {price:,} 超过上限 {limit:,}，不跟价。", "bad"
    if (settings and settings.play
            and (snap["state"].get("item_memory") or snap["state"].get("likely_complete_cats"))):
        return f"下一档 {price:,}。估价含补充信息，能否跟价还取决于原始盘面复核和余额等条件。", "muted"
    return f"下一档 {price:,} 在上限内，还需核实本人报价、次数、余额、倒计时和按钮。", "accent"


def issue_detail(end):
    return end["receipt_issue"].removesuffix("，箱值未核实")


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
                            self.tip(outcome(end), "accent" if end.get("receipt_issue") else "muted")))
        stack.addWidget(self.text(bid_summary(game.get("confirmed_bid")), bold=True))
        if end.get("receipt_issue"):
            stack.addWidget(self.tip(issue_detail(end), "accent"))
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
        unverified = sum(bool((g["settlement"] or {}).get("receipt_issue")) for g in self.matches)
        unfinished = len(self.matches) - stats["finished"] - unverified
        pending = f"未结算 {unfinished} 局" + (f" · 未核实 {unverified} 局" if unverified else "")
        page.stack.addLayout(self.metrics(
            ("拍前平均绝对误差", money(stats["mae"]), f"最后估价对箱值 · {stats['mae_count']} 局"),
            ("已结算", f"{stats['finished']} 局", pending)))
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
            stack.addWidget(self.text(bid_summary(game.get("confirmed_bid"))))
            if end.get("receipt_issue"):
                stack.addWidget(self.tip(issue_detail(end), "accent"))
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
            self.settlement(page, end, game["last"], game.get("confirmed_bids", ()))
        elif game.get("confirmed_bid"):
            page.stack.addWidget(self.text(bid_summary(game["confirmed_bid"])))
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
        self.snapshot(page, snap, historic=True, rush=snap.get("rush"))
        if end:
            from auction.review_labels import review_lines
            answers = review_lines(end, snap["state"].get("options"), game["last"]["state"].get("known"))
            if answers:
                card = page.card(self.title("结算反推 · 当时可选线索"))
                card.addWidget(self.tip("用结算盘、箱值和其他已知数字核对，包含未购买的卡。多解和随机抽取保留不确定性。"))
                for key, value in answers:
                    card.addWidget(self.text(f"#{key}  {clue_name(key).rstrip('。')}    {value}"))
            self.final_board(page, end)
        return page

    def settlement(self, page, end, last, prices=()):
        value, profit = end.get("actual"), end.get("net")
        stack = page.card(self.title("本局结算"), self.badge(outcome(end), "blue", "sky"))
        stack.addWidget(self.text(bid_summary(end.get("confirmed_bid")), bold=True))
        if len(prices) > 1:
            stack.addWidget(self.tip("已确认的本人报价  " + " · ".join(map(money, prices))))
        if end.get("receipt_issue"):
            stack.addWidget(self.tip(issue_detail(end) + "，未计入战绩统计。", "accent"))
            return
        med = last["result"].get("median")
        diff = money(med-value, True) if med is not None and value else "—"
        stack.addLayout(self.metrics(
            ("实际箱值", money(value), f"估价偏差  {diff}"),
            ("我的净收益", money(profit, True), f"拍前估价  {money(med)}", self.profit_color(profit)), True))
        gross = received(end)
        if gross is not None:
            cost = gross - profit
            stack.addLayout(row(self.tip("落拍分红  " + money(gross)), None,
                                self.tip("入场及局内花费  " + money(cost))))

    def final_board(self, page, end):
        b = end.get("settlement_board") or {}
        stack = page.card(self.title("结算棋盘"), self.tip("结算画面识别"))
        suspect = bool(end.get("receipt_issue"))
        if suspect:
            stack.addWidget(self.tip("画面可能未展示完整，空白处表示未知。", "accent"))
        if b.get("items"):
            filled = b.get("occupied_cells", "—")
            status = "轮廓完整" if not suspect and b.get("status") == "complete" else "部分识别"
            stack.addWidget(self.text(f"{status}   ·   占 {filled} 格   ·   已认出 {b.get('identified',0)} 件藏品",
                                      "muted"))
            stack.addWidget(Board(b["items"], dark=self.settings.dark, grid=None if suspect else b.get("grid")))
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

    def beta_card(self, page, data, historic):
        """Display recorded forecasts only. Never fit on the game under review."""
        if not isinstance(data, dict) or not all(isinstance(data.get(k), dict)
                for k in ("hidden_count", "hidden_value", "opponent", "confidence")):
            return
        title = "拍前 AI 预测" if historic else "AI 预测"
        stack = page.card(self.title(title), self.badge("Beta  ·  整箱 P50 已含隐藏价值", "blue", "sky"))
        stack.setSpacing(7)
        entries, notes = self.beta_info(data)
        for i, (name, note, figure, tooltip) in enumerate(entries):
            if i == len(entries)-2:
                board, rates, tip = cnn_lines(data)
                if board:
                    for text in (board, rates):
                        label = self.text(text, "blue", 12)
                        label.setToolTip(tip)
                        stack.addWidget(label)
                stack.addWidget(line())
            title = self.text(name, "ink", 13, wrap=False)
            title.setFixedWidth(88)
            note = self.tip(note)
            num = self.text(figure, "blue" if figure != "—" else "muted", 15, True, False)
            for widget in (title, note, num):
                widget.setToolTip(tooltip)
            stack.addLayout(row(title, (note, 1), num))
        if ref := terminal_note(data.get("terminal")):
            stack.addWidget(self.text(ref, "blue", 12, True))
        for text, tone in notes:
            stack.addWidget(self.tip(text, tone))

    @staticmethod
    def beta_info(data):
        count, value = data.get("hidden_count", {}), data.get("hidden_value", {})
        rival, confidence = data.get("opponent", {}), data.get("confidence", {})
        entries, notes = value_rows(data), []
        pressure = rival.get("pressure")
        rival_bid = rival.get("rival_bid")
        opponent_note = (f"触及上限概率 {percent(pressure)}" if pressure is not None
                         else "预估最高价" if rival_bid is not None else rival.get("reason", "数据不足"))
        figure = rival_figure(rival)
        tip = ("对手最终最高报价均值及达到数学上限的概率。"
               + str(rival.get("reason", "")) + f"。相似局有效样本约 {rival.get('support', 0)} 局。")
        if rival.get("rate") is not None:
            tip += ("本轮对手抢拍率 " if rival.get("scope") == "phase" else "本轮全场提前率 ") + percent(rival["rate"])
        if rival.get("pass_dividend") is not None:
            tip += (f"。若让对手拍走，按 P50 估算分红 {money(rival['pass_dividend'])}，"
                    f"覆盖当前花费的概率 {percent(rival.get('pass_recovery'))}。")
        elif rival.get("at_quote"):
            scenario = rival["at_quote"]
            text = "若按现价落拍，净收益试算  P50 " + money(scenario.get("net"), True)
            if "high_net" in scenario:
                text += "  ·  P90 " + money(scenario["high_net"], True)
            notes.append((text, "muted"))
            tip += ("仅按当前对手报价和入场费试算，已扣我方全部已知成本。"
                    f"按 P50 箱值，对手报到 {money(scenario.get('break_even_bid'))} 可回本。")
        entries.append(("对手最高价预测", opponent_note, figure, tip))
        if rival.get("last_round") and rival.get("pass_dividend") is not None:
            notes.append((f"若放弃跟价，预计分红 {money(rival['pass_dividend'])}  ·  "
                          f"回本概率 {percent(rival.get('pass_recovery'))}", "muted"))
        rate = confidence.get("rate")
        note = "P50 误差 ≤ 20%" if rate is not None else confidence.get("reason", "数据不足")
        explanation = "按同场次、角色和轮次估计，比较数学 P50 与实际箱值。"
        if confidence.get("pool_support"):
            explanation += f"另用 {confidence['pool_support']} 局跨轮校准，每局权重相同。"
        entries.append(("估价可信度", note, percent(rate), explanation + str(confidence.get("reason", ""))))
        details = []
        if count.get("support") or value.get("support"):
            details.append(f"棋盘 {max(count.get('support', 0), value.get('support', 0))} 局")
        if confidence.get("support"):
            details.append(f"同轮 {confidence['support']} 局")
        if rate is not None and type(confidence.get("error")) in (int, float):
            details.append(f"典型误差 {confidence['error']:.0%}")
        if details:
            notes.append(("  ·  ".join(details) + "。不参与出价。", "muted"))
        return entries, notes

    def compact_beta(self, stack, data):
        if not isinstance(data, dict):
            return
        rival = rival_figure(data.get("opponent", {}))
        rate = percent(data.get("confidence", {}).get("rate"))
        for text, amount, tip in compact_values(data):
            caption = self.text(text, "ink", 12)
            figure = self.text(amount, "blue", 12, True)
            caption.setToolTip(tip)
            figure.setToolTip(tip)
            stack.addLayout(row(caption, None, figure))
        board, _, tip = cnn_lines(data)
        if board:
            widget = self.tip(board, "blue")
            widget.setToolTip(tip)
            stack.addWidget(widget)
        if ref := terminal_note(data.get("terminal")):
            stack.addWidget(self.tip(ref, "blue"))
        stack.addWidget(self.tip(f"对手最高价 {rival}   ·   误差 ≤ 20% 的概率 {rate}"))

    def rush_card(self, page, hint, historic):
        def detail(text):
            return self.text(text, "muted", 12, wrap=False)

        decision = hint.get("decision")
        title = "AI 抢拍回顾" if historic else "AI 抢拍建议"
        verdict = VERDICTS.get(decision, "待核实")
        color = ("good", "mild") if decision == "consider" else ("blue", "sky")
        stack = page.card(self.title(title), self.badge(verdict, *color))
        stack.setSpacing(7)
        stack.addWidget(self.text(hint.get("reason", "")))
        if hint.get("fee"):
            right = ("抢后上限  " + money(hint["cap"]) if "cap" in hint
                     else "仅供参考" if historic else "仅提示，不会自动抢拍")
            stack.addLayout(row(detail("抢拍费  " + money(hint["fee"])), None, detail(right)))
        if type(hint.get("rate")) in (int, float):
            scope = "对手本轮抢拍率" if hint.get("scope") == "phase" else "全场本轮提前率"
            stack.addLayout(row(detail(f"{scope}  {hint['rate']:.0%}"), None,
                                detail("抢拍局对手均价  " + money(hint.get("rival_bid")))))
            delta = hint.get("delta")
            if "rush_dividend" in hint:
                stack.addWidget(line())
                stack.addLayout(self.metrics(
                    ("抢拍预计净收益", money(hint.get("rush_net"), True),
                     "含分红期望  " + money(hint["rush_dividend"]), self.profit_color(hint.get("rush_net"))),
                    ("等待预计净收益", money(hint.get("wait_net"), True),
                     "含分红期望  " + money(hint.get("wait_dividend")), self.profit_color(hint.get("wait_net"))), True))
            stack.addLayout(row(detail("抢拍与等待的估计差额  ·  已扣费"), None,
                                self.text(money(delta, True), bold=True, wrap=False)))
            if (delta or 0) > 0 and hint.get("conservative_delta", 1) <= 0:
                stack.addLayout(row(detail("按 P25 复算"), None,
                                    self.text(money(hint["conservative_delta"], True), "bad", bold=True)))
            if hint.get("break_even_bid"):
                stack.addLayout(row(detail("抢拍后靠分红回本的概率"), None,
                                    self.text(percent(hint.get("recovery_rate")), "blue", 13, True)))
                stack.addWidget(self.tip(f"按 P50 估算，对手报到 {money(hint['break_even_bid'])} "
                                         "可靠分红回本。门槛只计对手入场费。"))
            if "one_tick_delta" in hint:
                stack.addLayout(row(detail("假如落拍时对手多加一档"), None,
                                    self.text("比等待 " + money(hint["one_tick_delta"], True), "blue", 13, True)))
                if "response_threshold" in hint:
                    stack.addWidget(self.tip(f"落拍时对手多加一档的比例需超过约 {percent(hint['response_threshold'])} "
                                             "才有望回本并胜过等待。额外加价仅作试算。", "accent"))
            stack.addWidget(self.tip("相似对局估算，无法保证收益。仅提示，不会自动抢拍。"))

    def interval_lines(self, stack, result, *, compact=False):
        if result.get("mode") == "算术锁价":
            if compact:
                stack.addWidget(self.tip("算术锁价"))
            return
        band = calibrated_interval(result)
        if band:
            title = f"实战校准 · {band['matches']:,} 局" if compact else "实战校准区间"
            bounds = f"{money(band['low'])}  –  {money(band['high'])}"
            stack.addLayout(row(self.tip(title, "blue"), None, self.text(bounds, "blue", bold=True, wrap=False)))
        if not compact or all(result.get(k) is not None for k in ("low", "high")):
            bounds = f"{money(result.get('low'))}  –  {money(result.get('high'))}"
            stack.addLayout(row(self.tip("模拟 P10 – P90"), None, self.text(bounds, bold=not band, wrap=False)))
        if band and not compact:
            stack.addWidget(self.tip(calibration_note(band)))

    def snapshot(self, page, snap, historic=False, rush=None):
        s, r = snap["state"], snap["result"]
        cap, warnings = r.get("bid_cap"), r.get("warnings") or []
        quantile = selected_quantile(r)
        paused = bool(warnings and not quantile)
        median = money(r.get("median"))
        cap_text = "暂停付款" if paused else "暂不出价" if cap == 0 else money(cap)
        cap_hint = "已扣入场费和局内投入"
        cap_label = bid_cap_label(r, quantile)
        if not historic and self.settings.play and not paused:
            limit = self.settings.max_bid
            cap_hint = f"终拍另限 {money(limit)}" if limit else "自动终拍已关闭"
        page.stack.addLayout(self.metrics(
            ("整箱估价  ·  P50", median, estimate_band(r)),
            (cap_label, cap_text, cap_hint, "bad" if paused else "accent" if quantile else "good")))
        for warning in warning_lines(r):
            page.stack.addWidget(label(warning, self.c["accent" if quantile else "bad"], 13,
                                       True, wrap=True, fill=self.c["tint" if quantile else "warn"]))
        if hint := tail_note(snap):
            page.stack.addWidget(self.tip(hint))
        self.beta_card(page, r.get("beta"), historic)
        if isinstance(rush, dict):
            self.rush_card(page, rush, historic)
        if snap.get("final"):
            f = snap["final"]
            stack = page.card(self.title("终拍读数"), self.tip("以游戏实时画面为准"))
            if not historic and self.settings.play and self.settings.max_bid:
                stack.addWidget(self.text(bid_mode_summary(self.settings), "blue", bold=True))
            stack.addWidget(self.text(f"最高价  {money(f.get('highest'))}      预览价  {money(f.get('preview'))}"))
            price = verified_bid(snap)
            own = money(price) if price else "未读到"
            title = "该帧本人已报" if historic else "本人已报"
            stack.addWidget(self.text(f"{title}  {own}      剩余次数  {money(f.get('left'))}"))
            if note := final_hint(snap, None if historic else self.settings):
                stack.addWidget(self.tip(*note))
            if r.get("low_sample_caps"):
                stack.addWidget(line())
                stack.addWidget(self.tip("各分位数扣费后的终拍上限"))
                for key, value in r["low_sample_caps"].items():
                    used = key.upper() == quantile
                    stack.addLayout(row(self.text(key.upper(), "accent" if used else "muted", bold=used),
                                        None, self.text(money(value), bold=used)))
        if r.get("ranking") or snap.get("offers") or snap.get("stage") in ("线索购买","线索拍卖"):
            self.rankings(page, snap, historic)
        self.estimate_details(page, snap)
        self.board_details(page, snap)

    def estimate_details(self, page, snap):
        s, r = snap["state"], snap["result"]
        eff = r.get("effective_samples")
        quantile = selected_quantile(r)
        paused = r.get("warnings") and not quantile
        mode = r.get("mode") or "数学估价"
        stack = page.card(self.title("估价依据"), self.badge(mode, "blue", "sky"))
        page.distribution_heading = add_distribution(self, stack, r)
        self.interval_lines(stack, r)
        stack.addLayout(row(self.tip("平均估价"), None, self.text(money(r.get("mean")))))
        ref = r.get("refined") or {}
        if ref.get("median") is not None:
            stack.addLayout(row(self.tip("联合估价参考 · P50"), None, self.text(money(ref["median"]), "blue", bold=True)))
            stack.addWidget(self.tip("结合箱价分布及可用的棋盘和多线索约束，仅供比较，不调整付款上限。"))
        if "shapes" in ref:
            support = f"有效形状组合约 {ref['shapes']:g} 组（相同尺寸组合合并计算）"
            if ref.get("joint_support") is not None:
                support += f"。同时通过分组检查的模拟权重 {ref['joint_support']:.1%}"
            stack.addWidget(self.tip(support))
        stack.addLayout(row(self.text("入场费  /  局内累计投入", "muted", 12, wrap=False), None,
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
            note = f"本次按 {quantile} 扣除入场费和局内投入，再向下取到可出价档位。每次只核对下一档，不直接按上限报价。"
        elif paused:
            note = "该快照暂停付款。低样本策略只适用于终拍，模拟估值完全相同或还有其他警告时仍会暂停。"
        else:
            normal = r.get("normal_bid", DEFAULT_NORMAL_BID)
            basis = ""
            if normal in NORMAL_BIDS:
                value = r.get(NORMAL_BID_FIELDS[normal])
                amount = f"（{money(value)} 币）" if type(value) is int else ""
                basis = f"常规上限取 {normal.upper()}{amount}，"
            note = basis + "扣除入场费和局内投入，再向下取到可出价档位。低于起拍价时上限为 0。"
        stack.addWidget(self.tip(note))

    def board_details(self, page, snap, *, expanded=False):
        s, r = snap["state"], snap["result"]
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
                if not expanded:
                    sample.hide()
                page.example = sample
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
        if not historic and self.settings.play and snap.get("stage") == "线索拍卖":
            stack.addWidget(self.text("公共线索竞价  " + public_bid_summary(self.settings), "blue", bold=True))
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
            if not repeat and type(card.get("decision_net")) is int:
                extra += "    竞价试算 " + money(card["decision_net"], True) + "（已扣卡费，仅供参考）"
            if not repeat and card.get("basis"):
                extra += "    " + card["basis"]
            stack.addWidget(self.tip(extra or "已知信息可以推出，跳过。"))
        if ranking:
            stack.addWidget(self.tip("按评分从高到低比较，实际购买还需核对报价、预算和付款条件。"))
