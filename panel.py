"""Unified desktop entry point. The optional manual calculator still uses Tk."""
import sys


if __name__ == "__main__" and "--check-bundle" in sys.argv and getattr(sys, "frozen", False):
    import json
    from app_paths import BUNDLE_ROOT
    from auction import predict
    from auction.beta import Beta
    from automation.vision import load_reader
    from ui.window import Assistant
    from windows_capture import WindowsCapture

    load_reader()
    sample = json.loads((BUNDLE_ROOT / "examples/round.json").read_bytes())
    # Import the desktop graph and exercise the read-only branch without
    # opening a window, loading a personal archive or starting capture.
    predict(sample, samples=512, beta=Beta(50000, "叶瞬光"))
    sys.exit(0)


if __name__ == "__main__" and "--manual" not in sys.argv:
    try:
        from ui.window import main
        main()
    except Exception as exc:
        if sys.stderr is not None:
            raise
        import ctypes
        hint = ("请完整解压便携包后再运行。" if getattr(sys, "frozen", False)
                else "请检查虚拟环境，安装 requirements.txt 并准备图鉴。")
        ctypes.windll.user32.MessageBoxW(0, f"启动失败。{exc}\n{hint}", "拍卖助手", 16)
        sys.exit(1)
    sys.exit()

import json
import time
import tkinter as tk
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from decimal import Decimal, InvalidOperation
from tkinter import messagebox, ttk

from auction import DATA, LOG, predict, record
from auction.beta import Beta, summary as beta_summary
from auction.boards import load_crop
from auction.metadata import GRADES, GROUPS
from auction.receipts import receipt_bids
from ui.history import auto_events, calibrated_interval, calibration_note


BG, CARD, FIELD, EDGE = "#14181c", "#20272c", "#2b343b", "#3c484f"
FG, QUIET, LIME, MINT, GOLD, RED = "#f3f6f7", "#b0bec6", "#dcf678", "#8ee3cd", "#ffda8b", "#ff9b8f"
FONT, NUM = "Microsoft YaHei UI", "Consolas"
ROOMS = {50000: "新贵场 · 5万", 100000: "富豪场 · 10万", 0: "免费场 · 0"}
ROUNDS = [f"第 {n} 回合" for n in range(1, 5)] + ["最终竞拍"]
PRICES = {0: 1000, 50000: 3000, 100000: 6000}
AGENTS = {a["name"]: a["skill"] for a in DATA["agents"]}
SKILLS = {s["id"]: s for s in DATA["skills"]}
CLUES = {c["id"]: c for c in DATA["clues"]}
INPUTS = [i for i in CLUES if 8001 <= i <= 8519 and i != 8206]
CATS = sorted({item["cat"] for item in DATA["items"]})
FACT_NAMES = {"per_cell": "每格均价", "area": "占格", "count": "件数", "avg": "每件均价"}
# Keep the game's numbered cards separate from manually entered group statistics.
FACT_INPUTS = [*INPUTS, ("全箱", "avg")]
FACT_INPUTS.extend((scope, kind) for scope in (*GRADES, *CATS) for kind in FACT_NAMES
                   if (scope, kind) not in GROUPS.values())
SHAPES = sorted({f"{item['w']}×{item['h']}" for item in DATA["items"]})
TABS = ["手填线索", "藏品", "候选比较", "结算", "自动记录"]


def title(i):
    name = CLUES[i]["preview"].split("为?")[0].rstrip("。")
    if i in (5001, 5002, 5004):
        return {5001: "随机1种品类的全部品质", 5002: "随机2种品类的全部品质",
                5004: "随机1种品类的全部完整信息"}[i]
    if i in (8515, 8516, 8518, 8519):
        size = {8515: 1, 8516: 2, 8518: 4, 8519: 6}[i]
        return f"{size} 格藏品的单件均价"
    return (name.replace("随机显示", "随机").replace("所有藏品占格每格", "全箱每格")
            .replace("平均单件价值", "单件均价").replace("随机1件", "随机一件")
            .replace("藏品的轮廓、品质和品类", "的轮廓、品质、品类"))


def amount(value):
    return "—" if value is None else f"{value:,.0f}"


def input_label(key):
    if isinstance(key, tuple):
        scope, kind = key
        group = scope + "级" if scope in GRADES else scope
        return f"补充  {group}  {FACT_NAMES[kind]}"
    return f"{key}  {title(key)}"


def board_layout(raw):
    """Only render complete, non-overlapping rectangles from the current result."""
    if not isinstance(raw, dict) or not raw.get("rects"):
        return None
    try:
        cells = raw["cells"]
        if type(cells) is not int or not 1 <= cells <= 120:
            return None
        rects, occupied = [], set()
        for rect in raw["rects"]:
            x, y, w, h = (rect[key] for key in ("x", "y", "w", "h"))
            if any(type(i) is not int or i < 1 for i in (x, y, w, h)) or x + w > 13 or y + h > 11:
                return None
            tiles = {(col, row) for col in range(x, x + w) for row in range(y, y + h)}
            if occupied & tiles:
                return None
            occupied.update(tiles)
            rects.append((x, y, w, h, rect.get("fixed") is True))
        return cells, tuple(rects)
    except (KeyError, TypeError, AttributeError):
        return None


def parse_number(text, name, *, digits=0, optional=False):
    text = text.strip().replace(",", "").replace("，", "")
    if optional and not text:
        return None
    try:
        n = Decimal(text)
        if n.is_finite() and 0 <= n <= 10**10 and n == round(n, digits):
            return float(n) if digits else int(n)
    except InvalidOperation:
        pass
    rule = "非负数，最多两位小数" if digits else "非负整数"
    raise ValueError(f"{name}请填{rule}。金额请填游戏原值。")


def clue_value(i, text):
    if isinstance(i, tuple):
        return parse_number(text, input_label(i), digits=2 if i[1] in ("per_cell", "avg") else 0)
    if i == 8001:
        grade = text.strip().upper()
        if grade not in ("Z", "S", "A", "B", "C"):
            raise ValueError("最高品质请填 Z、S、A、B 或 C。")
        return grade
    return parse_number(text, title(i), digits=2 if i == 8002 or i >= 8502 else 0)


def latest_auto(path):
    return next(auto_events(path),None)


def recent_views(path):
    """Newest event first, followed by distinct earlier snapshots of that match."""
    rows = []
    for row in auto_events(path):
        if rows and row.get('match_id')!=rows[0].get('match_id'):
            break
        if not rows or row.get('event')=='snapshot':
            rows.append(row)
    if rows and rows[0].get("event") == "settlement":
        price = max((price for row in rows for price in receipt_bids(row)), default=None)
        if price:
            rows[0]["confirmed_bid"] = price
    return rows


def view_name(row):
    stamp = str(row.get('ts') or '')[11:19]
    turn = row['state'].get('round')
    name = '终拍' if turn==5 else f'第 {turn} 轮'
    stage = row.get('stage') or '快照'
    if row.get('event') == 'settlement' or row.get('actual') is not None:
        stage = '结算'
    n = len(row['result'].get('ranking') or [])
    return f"{stamp}    {name}  {stage}" + (f"  ·  {n} 张线索" if n else "")


def collector_status(path):
    """Only a fresh recording heartbeat can identify a live auction."""
    launch = "打开「启动拍卖助手.cmd」，在设置中开启数据采集后启动读屏。"
    try:
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict) or type(data["active"]) is not bool:
            raise ValueError
        message = " ".join(str(data.get("status") or "").split())
        if not data["active"]:
            return "采集已停止", message or launch, GOLD, None
        if not -2 <= time.time() - float(data["ts"]) <= 15:
            return "采集已离线", "超过 15 秒未更新，请检查采集窗口。", RED, None
        if data["recording"] is not True:
            return "采集已关闭", "本局仅显示实时建议，不保存新记录。", GOLD, None
        mode = "自动操作" if data.get("play") else "手动操作"
        match = data.get("match_id") or None
        return "采集在线", f"{mode}  ·  {message or '等待拍卖画面'}", MINT if match else GOLD, match
    except FileNotFoundError:
        return "采集未启动", launch, GOLD, None
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return "采集状态未知", "无法读取采集状态，稍后自动重试。", RED, None


def label(p, text="", color=FG, size=13, bold=False, font=FONT, **kw):
    return tk.Label(p, text=text, bg=p["bg"], fg=color, anchor="w", justify="left",
                    font=(font, -size, "bold" if bold else "normal"), bd=0, padx=0, pady=0, **kw)


def line(p, pady=4, bg=None):
    row = tk.Frame(p, bg=bg or p["bg"])
    row.pack(fill="x", pady=pady)
    return row


def button(p, text, fn, bg=FIELD, fg=FG, **kw):
    return tk.Button(p, text=text, command=fn, fg=fg, bg=bg, relief="flat", bd=0, cursor="hand2",
                     padx=9, pady=4, font=(FONT, -13, "bold"), activebackground=MINT,
                     activeforeground=BG, disabledforeground="#869298", **kw)


def combo(p, values, width):
    b = ttk.Combobox(p, values=list(values), font=(FONT, -13), width=width, height=12, state="readonly")
    b.current(0)
    return b


def entry(p, width, var=None):
    return tk.Entry(p, textvariable=var, width=width, font=(NUM, -15), fg=FG, bg=FIELD,
                    insertbackground=LIME, relief="flat", highlightthickness=1,
                    highlightcolor=MINT, highlightbackground=EDGE, selectbackground="#506152")


def listing(p, height):
    r = line(p, 2)
    box = tk.Listbox(r, height=height, font=(FONT, -13), activestyle="none",
                     exportselection=False, bd=0, highlightthickness=0, bg=CARD, fg=FG,
                     selectbackground="#3d504d", selectforeground=MINT)
    scroll = ttk.Scrollbar(r, command=box.yview)
    box.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    box.pack(fill="x", expand=True)
    return box


def toggle(p, text, var, fn):
    return tk.Checkbutton(p, text=text, variable=var, command=fn, bg=p["bg"], fg=FG, bd=0,
                          activeforeground=LIME, activebackground=p["bg"], selectcolor=FIELD,
                          font=(FONT, -13), cursor="hand2", highlightthickness=0)


class Panel:
    def __init__(self, root):
        self.root = root
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.snapshot = self.result = self.state = self.auto = self.stamp = None
        self.heartbeat = None
        self.live_record = False
        self.history = []
        self.log_stamp = None
        self.closed = False
        self.tab = 0
        self.match_id = uuid.uuid4().hex
        self.known, self.items, self.options, self.costs = {}, [], [], {}
        self.pin = tk.BooleanVar(value=True)
        self.red, self.cells, self.spent = [tk.StringVar() for _ in range(3)]
        self.exact = tk.BooleanVar(value=True)
        self.cats = {c: tk.BooleanVar() for c in CATS}
        self.grades = {q: tk.BooleanVar() for q in "ZSABC"}
        self.query = tk.StringVar()
        root.title("绝区零 · 拍卖助手")
        root.configure(bg=BG, padx=12, pady=8)
        root.attributes("-topmost", True)
        root.resizable(False, False)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", background=FIELD, foreground=FG, bordercolor=EDGE,
                        lightcolor=EDGE, darkcolor=EDGE, arrowcolor=QUIET, troughcolor=CARD)
        style.configure("TCombobox", padding=4, fieldbackground=FIELD, insertcolor=FG)
        style.map("TCombobox", fieldbackground=[("readonly", FIELD)],
                  foreground=[("readonly", FG)], selectbackground=[("readonly", FIELD)],
                  selectforeground=[("readonly", FG)])
        root.option_add("*TCombobox*Listbox.background", FIELD)
        root.option_add("*TCombobox*Listbox.foreground", FG)
        root.option_add("*TCombobox*Listbox.selectBackground", "#47564c")
        root.option_add("*TCombobox*Listbox.font", (FONT, -13))
        self.make_header()
        self.body = line(root, 0)
        self.make_config()
        nav = line(self.body)
        self.tabs, self.pages = [], []
        for i, name in enumerate(TABS):
            b = button(nav, name, lambda idx=i: self.show(idx))
            b.pack(side="left", expand=True, fill="x", padx=1)
            self.tabs.append(b)
        # Stack pages in the same grid cell to prevent resizing during play.
        deck = tk.Frame(self.body, bg=BG, width=448, height=275)
        deck.pack(fill="x")
        deck.grid_propagate(False)
        deck.columnconfigure(0, weight=1)
        deck.rowconfigure(0, weight=1)
        for make in (self.make_known, self.make_items, self.make_options, self.make_settle, self.make_auto):
            page = tk.Frame(deck, bg=BG)
            page.grid(row=0, column=0, sticky="nsew")
            self.pages.append(page)
            make(page)
        self.make_details(deck)
        self.make_board(deck)
        self.status = label(self.body, color=QUIET, size=12, wraplength=440)
        self.status.pack(fill="x", pady=(3, 6))
        self.actions = tk.Frame(self.body, bg=BG)
        self.calc = button(self.actions, "估价与选线索", self.calculate, LIME, BG)
        self.calc.pack(side="left", expand=True, fill="x", ipady=2)
        self.save = button(self.actions, "记录拍前估价", self.save_snapshot)
        self.save.pack(side="left", expand=True, fill="x", ipady=2, padx=(6, 0))
        for var in (self.red, self.cells, self.spent):
            var.trace_add("write", lambda *_: self.changed())
        for b in (self.agent, self.room, self.round):
            b.bind("<<ComboboxSelected>>", self.changed)
        self.query.trace_add("write", lambda *_: self.render_options())
        self.render_options()
        self.changed()
        self.poll_log()
        self.show(4)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def make_header(self):
        r = line(self.root, (0, 7))
        label(r, "拍卖助手", LIME, 16, True).pack(side="left")
        self.fold = button(r, "收起", self.collapse)
        self.fold.pack(side="right")
        self.header_action = button(r, "新一局", self.reset)
        self.header_action.pack(side="right", padx=5)
        opacity = combo(r, ["100%", "90%", "80%", "70%", "60%"], 5)
        opacity.pack(side="right")
        opacity.bind("<<ComboboxSelected>>", lambda _: self.root.attributes("-alpha", 1 - opacity.current() / 10))
        label(r, "不透明度 ", QUIET, 12).pack(side="right")
        toggle(r, "置顶", self.pin, lambda: self.root.attributes("-topmost", self.pin.get())).pack(side="right", padx=4)
        card = tk.Frame(self.root, bg=CARD, padx=12, pady=7)
        card.pack(fill="x")
        r = line(card, 0)
        self.mode = label(r, color=QUIET, size=12)
        self.mode.pack(side="left")
        self.more = label(r, color=MINT, size=12, cursor="hand2", takefocus=True)
        self.more.pack(side="left", padx=10)
        self.more.bind("<Button-1>", self.open_details)
        self.more.bind("<Return>", self.open_details)
        self.more.bind("<space>", self.open_details)
        self.board_link = tk.Button(r, text="查看可行排布 ›", command=self.open_board, font=(FONT, -12),
                                    fg=MINT, bg=CARD, bd=0, padx=3, pady=0, cursor="hand2",
                                    activebackground=FIELD, activeforeground=LIME)
        label(r, "出价上限", QUIET, 12).pack(side="right")
        r = line(card, 0)
        self.price = label(r, color=LIME, size=30, bold=True, font=NUM)
        self.price.pack(side="left")
        self.price.bind("<Button-1>", self.open_details)
        self.cap = label(r, color=MINT, size=24, bold=True, font=NUM)
        self.cap.pack(side="right")
        self.band = label(card, color=QUIET, size=12, wraplength=415)
        self.band.pack(fill="x")
        self.pick = label(card, color=GOLD, size=13, bold=True, wraplength=415)
        self.pick.pack(fill="x", pady=(5, 0))

    def make_details(self, deck):
        self.details = tk.Frame(deck, bg=BG)
        self.details.grid(row=0, column=0, sticky="nsew")
        r = line(self.details)
        label(r, "推断明细", MINT, 15, True).pack(side="left")
        button(r, "返回", lambda: self.show(self.tab)).pack(side="right")
        self.notes = tk.Text(self.details, font=(FONT, -13), bg=CARD, fg=FG, wrap="char",
                             width=1, height=1, padx=8, pady=7, spacing3=5,
                             bd=0, highlightthickness=0, state="disabled")
        scroll = ttk.Scrollbar(self.details, command=self.notes.yview)
        self.notes.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.notes.pack(fill="both", expand=True)
        self.notes.bind("<Escape>", lambda _: self.show(self.tab))
        self.deductions = []

    def open_details(self, _=None):
        if self.deductions:
            if not self.body.winfo_manager():
                self.collapse()
            self.overlay = "details"
            self.details.tkraise()
            self.notes.focus_set()

    def make_board(self, deck):
        self.layout = self.overlay = None
        self.board_page = tk.Frame(deck, bg=BG)
        self.board_page.grid(row=0, column=0, sticky="nsew")
        self.board = tk.Canvas(self.board_page, width=296, height=252, bg=CARD,
                               bd=0, highlightthickness=0, takefocus=True)
        self.board.pack(side="left")
        self.board.bind("<Escape>", lambda _: self.show(self.tab))
        self.board.bind("<Motion>", self.inspect_tile)
        self.board.bind("<Leave>", self.inspect_tile)
        side = tk.Frame(self.board_page, bg=BG)
        side.pack(side="left", fill="x", expand=True, padx=(10, 0))
        label(side, "可行排布", FG, 16, True).pack(fill="x")
        self.board_count = label(side, color=QUIET, size=12)
        self.board_count.pack(fill="x", pady=(1, 8))
        self.fixed_count = label(side, color=MINT)
        self.fixed_count.pack(fill="x")
        self.example_count = label(side, color=QUIET)
        self.example_count.pack(fill="x", pady=(2, 6))
        self.tile_info = label(side, color=FG, size=12, height=2)
        self.tile_info.pack(fill="x")
        label(side, "仅展示满足几何约束的一种排布，不能据此判断藏品或稀有度。",
              GOLD, 12, wraplength=138).pack(fill="x", pady=7)
        button(side, "返回", lambda: self.show(self.tab)).pack(fill="x")

    def open_board(self):
        if not self.layout:
            return
        if not self.body.winfo_manager():
            self.collapse()
        self.overlay = "board"
        self.draw_board()
        self.board_page.tkraise()
        self.board.focus_set()

    def draw_board(self):
        cells, rects = self.layout
        fixed = sum(r[-1] for r in rects)
        self.board_count.config(text=f"{len(rects)} 件   ·   占 {cells} 格")
        self.fixed_count.config(text=f"■  已定位   {fixed} 件")
        self.example_count.config(text=f"□  示例位置   {len(rects) - fixed} 件")
        c = self.board
        c.delete("all")
        left, top, step = 24, 23, 22
        self.tile_map = {}
        for col in range(13):
            x = left + col * step
            c.create_line(x, top, x, top + step * 10, fill=EDGE)
            if col:
                c.create_text(x - step / 2, 12, text=col, fill=QUIET, font=(NUM, -12))
        for row in range(11):
            y = top + row * step
            c.create_line(left, y, left + step * 12, y, fill=EDGE)
            if row:
                c.create_text(12, y - step / 2, text=row, fill=QUIET, font=(NUM, -12))
        for x, y, w, h, anchored in rects:
            x0, y0 = left + (x - 1) * step, top + (y - 1) * step
            tag = c.create_rectangle(x0 + 2, y0 + 2, x0 + w * step - 2, y0 + h * step - 2,
                                     outline=MINT if anchored else "#92a4b5", activeoutline=FG,
                                     fill="#285952" if anchored else "#37424e",
                                     width=2 if anchored else 1, dash=() if anchored else (4, 2),
                                     tags=("fixed" if anchored else "example",))
            self.tile_map[tag] = f"{'已定位' if anchored else '示例'}   {w} × {h}\n左上角 {x} 列 {y} 行"
        self.inspect_tile()

    def inspect_tile(self, event=None):
        active = self.board.find_withtag("current") if event and event.type == tk.EventType.Motion else ()
        self.tile_info.config(text=self.tile_map[active[0]] if active and active[0] in self.tile_map
                              else "悬停查看尺寸\n和左上角位置")

    def make_config(self):
        self.config = tk.Frame(self.body, bg=BG)
        self.config.pack(fill="x")
        self.manual_row = r = line(self.config, (9, 3))
        self.room = combo(r, ROOMS.values(), 13)
        self.agent = combo(r, AGENTS, 8)
        self.agent.set("叶瞬光")
        self.round = combo(r, ROUNDS, 8)
        for w in (self.room, self.agent, self.round):
            w.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.next = button(r, "下一轮", self.advance)
        self.next.pack(side="right")
        self.review_row = tk.Frame(self.config,bg=BG)
        label(self.review_row,"查看  ").pack(side="left")
        self.review = combo(self.review_row,["最新记录"],23)
        self.review.current(0)
        self.review.configure(height=14)
        self.review.bind("<<ComboboxSelected>>",self.select_view)
        self.review.pack(side="left", fill="x", expand=True)
        self.prev_view = button(self.review_row,"上一条",lambda:self.step_view(1))
        self.prev_view.pack(side="left",padx=4)
        self.next_view = button(self.review_row,"下一条",lambda:self.step_view(-1))
        self.next_view.pack(side="left")
        self.tip = label(self.config, color=QUIET, size=12, wraplength=445)
        self.tip.pack(fill="x")

    def make_known(self, p):
        r = line(p, (8, 4))
        label(r, "Z 红件", RED, 13, True).pack(side="left")
        entry(r, 4, self.red).pack(side="left", padx=(6, 12), ipady=3)
        label(r, "全箱占格").pack(side="left")
        entry(r, 5, self.cells).pack(side="left", padx=5, ipady=3)
        toggle(r, "确定", self.exact, self.changed).pack(side="left")
        entry(r, 9, self.spent).pack(side="right", ipady=3)
        label(r, "累计投入  ").pack(side="right")
        label(p, "占格未勾「确定」按下限。累计投入含线索费和抢拍费，留空按 0。", QUIET, 12).pack(fill="x")
        r = line(p, (10, 4))
        self.key = combo(r, [input_label(i) for i in FACT_INPUTS], 27)
        self.key.current(FACT_INPUTS.index(8002))
        self.key.pack(side="left", fill="x", expand=True)
        self.value = entry(r, 11)
        self.value.pack(side="left", padx=5, ipady=3)
        self.value.bind("<Return>", self.add_known)
        button(r, "添加", self.add_known).pack(side="right")
        label(p, "填游戏原值，均价可填小数，最高品质填字母。下拉末尾可补充分组数据。", QUIET, 12).pack(fill="x")
        self.facts = listing(p, 5)
        self.facts.bind("<Double-1>", self.edit_known)
        self.facts.bind("<Delete>", self.remove_known)
        r = line(p, 3)
        label(r, "同一线索再次添加会更新数值。", QUIET, 12).pack(side="left")
        button(r, "修改", self.edit_known).pack(side="right")
        button(r, "移除", self.remove_known).pack(side="right", padx=5)

    def make_items(self, p):
        label(p, "每件只填一次，未知留空。先选尺寸（宽×高），再选填左上角位置。", QUIET, 12).pack(fill="x", pady=5)
        r = line(p, 2)
        self.grade = combo(r, ["品质", *"ZSABC"], 4)
        self.shape = combo(r, ["尺寸", *SHAPES], 5)
        self.cat = combo(r, ["品类", *CATS], 8)
        self.item_price = entry(r, 10)
        for w in (self.grade, self.shape, self.cat):
            w.pack(side="left", padx=(0, 5), fill="x", expand=True)
        label(r, "单价  ").pack(side="left")
        self.item_price.pack(side="left", fill="x", expand=True, ipady=3)
        r = line(p, 2)
        self.item_x, self.item_y = entry(r, 4), entry(r, 4)
        for field, name in ((self.item_x, "列 1–12"), (self.item_y, "行 1–10")):
            label(r, name).pack(side="left")
            field.pack(side="left", ipady=3, padx=(6, 15))
        self.item_y.bind("<Return>", lambda _: self.add_item())
        button(r, "移除所选", self.remove_item).pack(side="right")
        button(r, "添加藏品", self.add_item, MINT, BG).pack(side="right", padx=5)
        self.item_box = listing(p, 4)
        self.item_box.bind("<Delete>", self.remove_item)
        r = line(p, (4, 1))
        label(r, "该品质或品类录全才勾选", GOLD, 13, True).pack(side="left", padx=(0, 8))
        for grade, var in self.grades.items():
            toggle(r, grade + "级", var, self.changed).pack(side="left", padx=2)
        r = line(p, 0)
        for i, (cat, var) in enumerate(self.cats.items()):
            toggle(r, cat, var, self.changed).grid(row=i // 3, column=i % 3, sticky="w", padx=(0, 30))

    def make_options(self, p):
        r = line(p, 5)
        label(r, "筛选  ").pack(side="left")
        entry(r, 18, self.query).pack(side="left", ipady=3, fill="x", expand=True)
        self.count = label(r, color=MINT)
        self.count.pack(side="left", padx=8)
        button(r, "清空候选", self.clear_options).pack(side="right")
        self.cards = listing(p, 4)
        self.cards.bind("<ButtonRelease-1>", self.toggle_card)
        self.cards.bind("<space>", self.toggle_card)
        r = line(p, 2)
        self.pricing = combo(r, ["个人选购", "线索竞拍"], 9)
        self.pricing.pack(side="left")
        self.pricing.bind("<<ComboboxSelected>>", self.change_pricing)
        self.card_id = combo(r, ["选中编号"], 9)
        self.card_id.pack(side="left", padx=5)
        self.card_id.bind("<<ComboboxSelected>>", self.show_cost)
        label(r, "费用  ").pack(side="left")
        self.quote = entry(r, 8)
        self.quote.pack(side="left", ipady=3, expand=True, fill="x")
        self.quote.bind("<Return>", self.apply_cost)
        button(r, "改价", self.apply_cost).pack(side="right", padx=(4, 0))
        label(p, "点选候选，双击排名录入。评分是预期绝对误差降幅减费用，非净收益。", QUIET, 12).pack(fill="x", pady=(3, 4))
        self.ranks = listing(p, 3)
        self.ranks.bind("<Double-1>", self.use_card)

    def make_settle(self, p):
        self.summary = label(p, color=MINT, size=15, bold=True, wraplength=437)
        self.summary.pack(fill="x", pady=(15, 8))
        label(p, "记录拍前估价后，填入结算页显示的藏品总价。", QUIET).pack(fill="x")
        label(p, "成交价选填。流拍请留空，金额不用扣除线索费或入场费。", QUIET).pack(fill="x", pady=(3, 13))
        r = line(p, 4)
        label(r, "实际总价  ").pack(side="left")
        self.actual = entry(r, 13)
        self.actual.pack(side="left", ipady=4)
        self.bid = entry(r, 13)
        self.bid.pack(side="right", ipady=4)
        label(r, "成交价  ").pack(side="right")
        self.settle = button(p, "保存结算", self.finish, MINT, BG)
        self.settle.pack(fill="x", pady=12)
        self.error = label(p, color=GOLD, size=14, bold=True)
        self.error.pack(fill="x")

    def make_auto(self, p):
        self.dataset = LOG.parent / "dataset"
        self.stats_stamp = None
        r = line(p, (7, 1))
        self.totals = label(r, color=LIME, size=15, bold=True)
        self.totals.pack(side="left")
        self.board_image = button(r, "结算实图", self.show_receipt, state="disabled")
        self.board_image.pack(side="right")
        self.pending = label(p, color=QUIET, size=12)
        self.pending.pack(fill="x", pady=2)
        self.profiles = listing(p, 2)
        self.log_info = label(p, color=MINT, bold=True, height=1)
        self.log_info.pack(fill="x", pady=(6, 2))
        self.log_detail = label(p, size=12, height=1)
        self.log_detail.pack(fill="x", pady=(0, 2))
        self.log_ranks = listing(p, 3)
        r = line(p, 4)
        label(r, "数据目录  ", QUIET, 12).pack(side="left")
        path = entry(r, 25)
        path.insert(0, str(self.dataset))
        path.config(state="readonly", readonlybackground=CARD)
        path.pack(side="left", fill="x", expand=True, ipady=3, padx=(0, 4))
        self.copy_button = button(r, "复制路径", self.copy_path)
        self.copy_button.pack(side="right")

    def copy_path(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(str(self.dataset))
        self.copy_button.config(text="已复制")
        self.root.after(1500, lambda: self.copy_button.config(text="复制路径"))

    def show_receipt(self):
        row = self.auto or {}
        board = row.get("settlement_board")
        if row.get("event")!="settlement" or not isinstance(board,dict):
            return
        try:
            image = tk.PhotoImage(master=self.root, data=load_crop(LOG.parent,board.get("image")),format="png")
        except (OSError, ValueError, tk.TclError):
            self.log_detail.config(text="结算实图缺失或校验失败，仍可查看箱值。")
            return
        popup = tk.Toplevel(self.root, bg=BG)
        popup.title("结算实图 · " + str(row.get("ts",""))[:19].replace("T"," "))
        popup.transient(self.root)
        popup.resizable(False,False)
        caption = f"结算箱值 {amount(row.get('actual'))}   ·   "
        if row.get("receipt_issue"):
            caption = "箱值未核实   ·   揭晓画面可能不完整，仅供复查"
        elif board.get("status")=="complete":
            caption += (f"{len(board['items'])} 件 / {board['occupied_cells']} 格"
                        f"   ·   已辨认名称 {board.get('identified',0)} 件")
        else:
            caption += "布局未核实，仅用于复查"
        label(popup, caption, MINT, 13, True).pack(pady=(12,6))
        popup.image = image
        # Release the Tk image while its interpreter and GUI thread are alive.
        popup.bind("<Destroy>", lambda event: setattr(popup, "image", None)
                   if event.widget is popup else None, add="+")
        tk.Label(popup, image=image, borderwidth=0).pack(padx=12, pady=(0,12))

    def refresh_progress(self):
        path = self.dataset / "summary.json"
        try:
            stat = path.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            if self.stats_stamp == stamp:
                return
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            total, ready, pending, rejected, samples = (
                int(data[k]) for k in ("matches", "complete", "incomplete", "rejected", "samples"))
            profiles = []
            for profile in data["profiles"]:
                room = ROOMS.get(int(profile["room"]), "未知场次")
                profiles.append(f"  {profile['agent']}    {room}     已配对 {int(profile['matches'])} 局"
                                f"     可训练 {int(profile['samples'])} 轮")
            self.totals.config(text=f"已配对 {ready:,} / {total:,} 局     可训练 {samples:,} 轮", fg=LIME)
            self.pending.config(text=f"完整结算棋盘 {int(data.get('boards',0)):,} 局     未结算 {pending:,} 局     异常 {rejected:,} 局",
                                fg=GOLD if rejected else QUIET)
            pos = self.profiles.yview()[0]
            self.profiles.delete(0, "end")
            self.profiles.insert("end", *(profiles or ["  尚无配对成功的对局"]))
            self.profiles.yview_moveto(pos)
            self.stats_stamp = stamp
        except FileNotFoundError:
            self.stats_stamp = None
            self.totals.config(text="采集进度   /   等待本地汇总", fg=QUIET)
            self.pending.config(text="拍前快照配对到有效的结算结果后，才会计入可训练轮次。", fg=QUIET)
            self.profiles.delete(0, "end")
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            self.stats_stamp = None
            self.totals.config(text="本地汇总暂不可用", fg=GOLD)
            self.pending.config(text="稍后自动重试。下方仍会刷新采集日志。", fg=QUIET)
            self.profiles.delete(0, "end")

    def show(self, i):
        self.tab = i
        self.overlay = None
        self.pages[i].tkraise()
        for j, b in enumerate(self.tabs):
            b.config(fg=LIME if j == i else QUIET, bg=FIELD if j == i else CARD)
        if i == 4:
            self.manual_row.pack_forget()
            self.review_row.pack(fill="x",pady=(9,3),before=self.tip)
            self.header_action.config(text="回到最新",command=self.follow_latest)
            self.actions.pack_forget()
            self.status.pack_forget()
            for b in (self.room, self.agent, self.round, self.next):
                b.configure(state="disabled")
        else:
            self.review_row.pack_forget()
            self.manual_row.pack(fill="x",pady=(9,3),before=self.tip)
            self.header_action.config(text="新一局",command=self.reset)
            self.status.pack(fill="x", pady=(3, 6))
            self.actions.pack(fill="x")
            for b in (self.room, self.agent):
                b.configure(state="disabled" if self.snapshot else "readonly")
            self.round.configure(state="readonly")
            self.next.config(state="normal" if self.round.current() < 4 else "disabled")
            self.tip.config(fg=QUIET)
            self.skill_tip()
        self.render()

    def collapse(self):
        if self.body.winfo_manager():
            self.body.pack_forget()
            self.fold.config(text="展开")
        else:
            self.body.pack(fill="x")
            self.fold.config(text="收起")

    def skill_tip(self):
        if self.tab != 4:
            skill = SKILLS[AGENTS[self.agent.get()]]
            self.tip.config(text=f"{skill['name']}  /  {skill['need']}")

    def notify(self, text, color=QUIET):
        self.status.config(text=text, fg=color)

    def changed(self, event=None):
        self.state = self.result = None
        self.ranks.delete(0, "end")
        self.skill_tip()
        self.next.config(state="normal" if self.round.current() < 4 else "disabled")
        self.notify("可直接估价，或先在「候选比较」勾选本轮线索。")
        if event and event.widget == self.round:
            self.clear_options()
        if event and event.widget == self.room:
            self.costs.clear()
            self.show_cost()
        self.render()

    def advance(self):
        self.round.current(min(4, self.round.current() + 1))
        self.clear_options()

    def refresh_known(self):
        self.facts.delete(0, "end")
        for i, value in self.known.items():
            self.facts.insert("end", f"  {input_label(i)}    {value}")
        self.changed()

    def add_known(self, _=None):
        i = FACT_INPUTS[self.key.current()]
        try:
            self.known[i] = clue_value(i, self.value.get())
        except ValueError as e:
            self.notify(str(e), RED)
            return
        self.value.delete(0, "end")
        self.refresh_known()
        self.facts.see("end")

    def edit_known(self, _=None):
        if self.facts.curselection():
            i = list(self.known)[self.facts.curselection()[0]]
            self.key.current(FACT_INPUTS.index(i))
            self.value.delete(0, "end")
            self.value.insert(0, str(self.known[i]))
            self.value.select_range(0, "end")
            self.value.focus_set()

    def remove_known(self, _=None):
        if self.facts.curselection():
            del self.known[list(self.known)[self.facts.curselection()[0]]]
            self.value.delete(0, "end")
            self.refresh_known()

    def add_item(self):
        item = {}
        if self.shape.current():
            item["w"], item["h"] = map(int, self.shape.get().split("×"))
        if self.grade.current():
            item["q"] = self.grade.get()
        if self.cat.current():
            item["cat"] = self.cat.get()
        try:
            price = parse_number(self.item_price.get(), "单价", optional=True)
            x = parse_number(self.item_x.get(), "列", optional=True)
            y = parse_number(self.item_y.get(), "行", optional=True)
            if x is not None or y is not None:
                if "w" not in item or x is None or y is None:
                    raise ValueError("定位藏品需要尺寸、列和行。位置未知时请同时留空列和行。")
                if x < 1 or y < 1 or x + item["w"] > 13 or y + item["h"] > 11:
                    raise ValueError("藏品超出棋盘，请核对左上角位置和尺寸。列从 1 到 12，行从 1 到 10。")
                for other in self.items:
                    if ("x" in other and x < other["x"] + other["w"] and other["x"] < x + item["w"]
                            and y < other["y"] + other["h"] and other["y"] < y + item["h"]):
                        raise ValueError(f"与第 {other['x']} 列、第 {other['y']} 行的藏品重叠，请核对位置。")
        except ValueError as e:
            self.notify(str(e), RED)
            return
        if price is not None:
            item["price"] = price
        if not item or price == 0 or not any(all(it[k] == v for k, v in item.items()) for it in DATA["items"]):
            self.notify("请至少填一项，并检查图鉴中是否有匹配的藏品。", RED)
            return
        if x is not None:
            item.update(x=x, y=y)
        self.items.append(item)
        shape = self.shape.get() if self.shape.current() else "—"
        position = f"     {x} 列 {y} 行" if x is not None else ""
        self.item_box.insert("end", f"   {item.get('q', '—')}   {shape}     {item.get('cat', '—')}     {amount(price)}{position}")
        self.item_box.see("end")
        for field in (self.item_price, self.item_x, self.item_y):
            field.delete(0, "end")
        self.changed()

    def remove_item(self, _=None):
        if self.item_box.curselection():
            idx = self.item_box.curselection()[0]
            del self.items[idx]
            self.item_box.delete(idx)
            self.changed()

    def render_options(self):
        query = self.query.get().strip().upper()
        pos = self.cards.yview()[0]
        self.cards.delete(0, "end")
        self.visible = []
        for i in sorted(CLUES, key=lambda c: c not in INPUTS and c != 8206):
            name = f"{i}    {title(i) if i in (5001,5002,5004) else CLUES[i]['preview']}"
            if query in name.upper():
                self.visible.append(i)
                self.cards.insert("end", f"  {'✓' if i in self.options else '＋'}   {name}")
                if i in self.options:
                    self.cards.itemconfig("end", fg=LIME)
        self.cards.yview_moveto(pos if query == getattr(self, "last_query", "") else 0)
        self.last_query = query
        self.count.config(text=f"选中 {len(self.options)}")

    def toggle_card(self, event=None):
        if event and event.keysym == "space" and self.visible:
            self.cards.selection_clear(0, "end")
            self.cards.selection_set("active")
        if self.cards.curselection():
            index = self.cards.curselection()[0]
            i = self.visible[index]
            if i in self.options:
                self.options.remove(i)
                self.costs.pop(str(i), None)
            else:
                self.options.append(i)
            self.card_id.config(values=self.options or ["选中编号"])
            self.card_id.current(max(0, len(self.options) - 1))
            self.show_cost()
            self.render_options()
            self.cards.activate(index)
            self.changed()
        return "break" if event and event.keysym == "space" else None

    def cost(self, i):
        room = list(ROOMS)[self.room.current()]
        price = (CLUES[i]["roomPrices"][[0, 50000, 100000].index(room)]
                 if self.pricing.current() else PRICES[room])
        return self.costs.get(str(i), price)

    def change_pricing(self, _=None):
        self.costs.clear()
        self.show_cost()
        self.changed()
        if self.pricing.current():
            self.notify("竞拍默认用起拍价。可选编号，填预期成交价后点「改价」。")

    def show_cost(self, _=None):
        self.quote.delete(0, "end")
        if self.options:
            self.quote.insert(0, self.cost(int(self.card_id.get())))

    def apply_cost(self, _=None):
        if self.options:
            try:
                self.costs[self.card_id.get()] = parse_number(self.quote.get(), "费用")
            except ValueError as e:
                self.notify(str(e), RED)
                return
            self.changed()
            self.show_cost()
            self.notify(f"已更新线索 {self.card_id.get()} 的费用。", MINT)

    def clear_options(self):
        self.options.clear()
        self.costs.clear()
        self.card_id.config(values=["选中编号"])
        self.card_id.current(0)
        self.show_cost()
        self.query.set("")
        self.changed()

    def use_card(self, _=None):
        if not (self.ranks.curselection() and self.result):
            return
        i = int(self.result["ranking"][self.ranks.curselection()[0]]["id"])
        if i in INPUTS:
            self.show(0)
            self.key.current(FACT_INPUTS.index(i))
            self.value.delete(0, "end")
            self.value.focus_set()
        else:
            self.show(0 if i == 8206 else 1)
        self.notify("请按实际结果填写，并更新「已知线索」里的累计支出。", GOLD)

    @staticmethod
    def display_ranks(box, result, historical=False):
        box.delete(0, "end")
        for n, row in enumerate(result.get("ranking", []), start=1):
            name = title(int(row["id"]))
            if row.get("redundant"):
                reason = " ".join(str(row.get("reason") or "").split()) or "已知"
                limit = 25 - len(name)
                if len(reason) > limit:
                    reason = reason[:limit - 1] + "…"
                box.insert("end", f" {n}  重复  {name}   ·   {reason}")
                box.itemconfig(n - 1, fg=QUIET)
                continue
            box.insert("end", f" {n}  {name}   费用 {amount(row['cost'])}   评分 {amount(row['score'])}")
            if historical:
                box.itemconfig(n - 1, fg=QUIET)
            elif n == 1 and row["score"] > 0:
                box.itemconfig(0, fg=LIME)

    def render(self):
        auto = self.tab == 4
        r = ((self.auto or {}).get("result") if auto else self.result) or {}
        self.save.config(state="normal" if self.result and not self.closed else "disabled")
        self.settle.config(state="normal" if self.snapshot and not self.closed else "disabled")
        self.summary.config(text="尚未记录拍前估价" if not self.snapshot else
                            f"{ROUNDS[self.snapshot[0]['round'] - 1]}  ·  拍前估价  {amount(self.snapshot[1]['mean'])}")
        historical = auto and bool(r) and not self.live_record
        heading, color = "整箱估价", QUIET
        if auto:
            status, message, color, _ = self.heartbeat
            heading = "实时估价" if self.live_record else status
            if self.live_record:
                self.tip.config(text=f"{status}  ·  {message}", fg=color)
            elif historical:
                self.tip.config(text="历史记录  ·  上方选择时间回看估价和线索排序，回到最新可跟随新局。",fg=QUIET)
            else:
                self.tip.config(text="等待采集数据  ·  如需手动输入，请选「手填线索」。", fg=QUIET)
        elif self.heartbeat and self.heartbeat[3] and not r:
            heading = "手填模式"
        subtitle = "历史估价" if historical else r.get("mode", "等待数据")
        self.mode.config(text=f"{heading}   /   {subtitle}", fg=color)
        deductions = list(r.get("deductions") or [])
        for card in r.get("ranking") or ():
            if card.get("basis"):
                deductions.append(f"{title(int(card['id']))} · {card['basis']}")
        if r.get("beta"):
            deductions.insert(0, beta_summary(r["beta"]))
        interval = calibrated_interval(r)
        if interval:
            deductions.insert(0, calibration_note(interval))
        self.price.config(text=amount(r.get("mean")), fg=QUIET if historical else LIME,
                          cursor="hand2" if deductions else "")
        if deductions != self.deductions:
            self.deductions = deductions
            self.more.config(text=f"推断明细  {len(deductions)} ›" if deductions else "",
                             takefocus=bool(deductions))
            self.notes.config(state="normal")
            self.notes.delete("1.0", "end")
            for i, text in enumerate(deductions, 1):
                self.notes.insert("end", f"{i}   {text}\n")
            self.notes.config(state="disabled")
            if not deductions and self.overlay == "details":
                self.overlay = None
                self.pages[self.tab].tkraise()
        layout = board_layout(r.get("layout"))
        if layout != self.layout:
            self.layout = layout
            if layout:
                self.board_link.pack(side="left")
                if self.overlay == "board":
                    self.draw_board()
            else:
                self.board_link.pack_forget()
                self.board.delete("all")
                if self.overlay == "board":
                    self.overlay = None
                    self.pages[self.tab].tkraise()
        self.cap.config(text="—" if historical else amount(r.get("bid_cap")))
        band = f"模拟 P10 – P90  {amount(r.get('low'))} – {amount(r.get('high'))}"
        if interval:
            band = (f"实战校准  {amount(interval['low'])} – {amount(interval['high'])}"
                    f"    参考 {interval['matches']:,} 局\n{band}")
        elif r.get("mode") == "算术锁价":
            band = "算术锁价"
        band += "     中位数  " + amount(r.get("median"))
        if r.get("ai") is not None:
            band += "    融合参考  " + amount(r["ai"])
        self.band.config(text=band)
        rows = r.get("ranking")
        if auto and self.review.current()>0:
            pick = "历史快照  ·  " + view_name(self.auto)
            if rows and rows[0].get("score",0)>0 and not rows[0].get("redundant"):
                pick += "  ·  当时首选 " + title(int(rows[0]["id"]))
        elif auto and not self.live_record:
            pick = message
        elif not auto and self.heartbeat and self.heartbeat[3] and not r:
            pick = "正在采集本局，点「自动记录」查看实时估价和线索排序。"
        elif rows and rows[0].get("redundant"):
            pick = "首项线索重复，建议跳过该项"
        elif rows:
            first = rows[0]
            pick = ("优先  " + title(int(first["id"])) + "    ·    费用 " + amount(first["cost"])
                    if first["score"] > 0 else "候选评分均未超过 0，建议跳过")
        else:
            pick = "暂无候选线索" if r or auto else "先填已知信息，未知项可留空"
        self.pick.config(text=pick)

    def collect(self):
        if any(field.get().strip() for field in (self.value, self.item_price, self.item_x, self.item_y)):
            raise ValueError("有未添加的线索或藏品，请先添加或清空输入框。")
        if self.options and parse_number(self.quote.get(), "费用") != self.cost(int(self.card_id.get())):
            raise ValueError("有未应用的费用，请在「候选比较」点「改价」。")
        known, group_facts = {}, {}
        for key, value in self.known.items():
            if isinstance(key, tuple):
                scope, kind = key
                group_facts.setdefault(scope, {})[kind] = value
            else:
                known[str(key)] = value
        for key, value, name in (("8206", self.red.get(), "红件数"),
                                 ("cells" if self.exact.get() else "min_cells", self.cells.get(), "占格")):
            if value.strip():
                known[key] = parse_number(value, name)
        return dict(room=list(ROOMS)[self.room.current()], agent=self.agent.get(),
                    round=self.round.current() + 1, known=known, items=list(self.items),
                    complete_cats=[c for c, v in self.cats.items() if v.get()],
                    complete_grades=[q for q, v in self.grades.items() if v.get()],
                    options=list(self.options), costs={str(i): self.cost(i) for i in self.options},
                    spent=parse_number(self.spent.get(), "累计投入", optional=True) or 0,
                    **({"group_facts": group_facts} if group_facts else {}))

    def calculate(self):
        try:
            self.state = self.collect()
        except ValueError as e:
            self.notify(str(e), RED)
            return
        self.result = None
        self.render()
        self.notify("正在估算整箱价值与候选线索…", MINT)
        self.calc.config(state="disabled")
        beta = Beta.load(self.state["room"], self.state["agent"])
        self.future = self.pool.submit(predict, self.state, beta=beta)
        self.root.after(50, self.check_result)

    def check_result(self):
        if not self.future.done():
            self.root.after(50, self.check_result)
            return
        self.calc.config(state="normal")
        if self.state is None:
            return
        try:
            self.result = self.future.result()
        except Exception as e:
            self.notify(str(e), RED)
            return
        self.render()
        self.display_ranks(self.ranks, self.result)
        warnings = self.result.get("warnings") or []
        self.notify("  ".join(warnings) or "估价完成。确认是实战局后，再记录拍前估价。", GOLD if warnings else MINT)

    def save_snapshot(self):
        if not self.result or self.closed:
            return
        try:
            self.collect()
        except ValueError as e:
            self.notify(str(e), RED)
            return
        if self.snapshot and self.snapshot[0] == self.state:
            self.notify("这次估价已经记录。")
            return
        try:
            record(self.match_id, self.state, self.result, source="panel")
        except (OSError, ValueError) as e:
            self.notify(f"记录失败  {e}", RED)
            return
        self.snapshot = self.state, self.result
        self.show(self.tab)
        self.notify("拍前估价已记录。结算时将使用本局最后一次记录。", MINT)

    def finish(self):
        if not self.snapshot or self.closed:
            return
        state, result = self.snapshot
        try:
            actual = parse_number(self.actual.get(), "实际总价")
            bid = parse_number(self.bid.get(), "成交价", optional=True)
            if actual <= 0:
                raise ValueError("实际总价须大于 0。")
            record(self.match_id, state, result, actual=actual, bid=bid, source="panel")
        except (OSError, ValueError) as e:
            self.notify(f"保存失败  {e}", RED)
            return
        self.closed = True
        self.state, self.result = self.snapshot
        self.render()
        diff = result["mean"] - actual
        self.error.config(text=f"估价减实价  {diff:+,.0f}    ·    相对误差  {abs(diff) / actual:.1%}")
        self.notify("已保存结算。下一场请点「新一局」。", MINT)

    def follow_latest(self):
        self.review.current(0)
        self.select_view()

    def step_view(self, delta):
        target = self.review.current()+delta
        if 0 <= target < len(self.history):
            self.review.current(target)
            self.select_view()

    def select_view(self, event=None):
        index = max(0,self.review.current())
        self.auto = self.history[index] if index<len(self.history) else None
        self.prev_view.config(state="normal" if index+1<len(self.history) else "disabled")
        self.next_view.config(state="normal" if index else "disabled")
        row = self.auto or {}
        state, r = row.get("state") or {}, row.get("result") or {}
        ts = row.get("ts", "")
        if isinstance(ts, (float, int)):
            ts = datetime.fromtimestamp(ts).strftime("%m-%d %H:%M:%S")
        elif isinstance(ts, str):
            ts = ts[5:19].replace("T", " ") if len(ts) >= 19 else ts
        stage = state.get("round", row.get("round"))
        stage_name = "最终竞拍" if stage == 5 else f"第 {stage} 回合" if stage else ""
        event = row.get("event")
        board = row.get("settlement_board")
        has_image = event=="settlement" and isinstance(board,dict) and board.get("image")
        self.board_image.config(state="normal" if has_image else "disabled")
        match = self.heartbeat[3]
        self.live_record = bool(index==0 and match and row.get("match_id") == match
                                and event != "settlement" and row.get("actual") is None)
        if event == "settlement" or row.get("actual") is not None:
            name = "结算"
            detail = f"实际总价  {amount(row.get('actual'))}      成交价  {amount(row.get('bid'))}"
            if isinstance(board,dict):
                status = "布局已核实" if board.get("status")=="complete" else "布局未核实"
                detail = f"实际总价  {amount(row.get('actual'))}     {status}"
                if not has_image:
                    detail += " · 无实图"
            if row.get("net") is not None:
                detail += f"      净收益  {amount(row['net'])}"
            if row.get("receipt_issue"):
                detail = "箱值未核实 · 揭晓画面可能不完整"
            if row.get("confirmed_bid"):
                detail += f"    本人最高确认出价  {amount(row['confirmed_bid'])}"
        elif event == "action" or row.get("selected_clue"):
            name = "操作"
            detail = str(row.get("stage") or "操作记录")
            if row.get("action"):
                detail += f"    尝试{row['action']}"
            if row.get("selected_clue"):
                detail += f"   线索 {row['selected_clue']}    费用 {amount(row.get('selected_cost'))}"
            elif row.get("submitted_bid") is not None:
                detail += f"   {amount(row['submitted_bid'])}"
            elif row.get("expected_bid") is not None:
                detail += f"   预计 {amount(row['expected_bid'])}"
            elif row.get("rejected_bid") is not None:
                detail += f"   未生效 {amount(row['rejected_bid'])}"
            elif row.get("next_preview") is not None:
                detail += f"   预览 {amount(row['next_preview'])}"
        else:
            name = "快照"
            detail = "  ".join(r.get("warnings") or []) or (
                f"{row.get('stage', '')}    已见 {len(state.get('items', []))} 件"
                f"    已知线索 {len(state.get('known', {}))} 条    已支出 {amount(state.get('spent'))}")
        room = ROOMS.get(state.get("room", row.get("room")), "")
        agent = state.get("agent", row.get("agent", ""))
        info = f"{name}   {ts}    {agent}    {room}    {stage_name}"
        if row and not self.live_record:
            info = "历史" + info
        self.log_info.config(text=info if row else "尚无自动记录",
                             fg=MINT if self.live_record else QUIET)
        self.log_detail.config(text=detail if row else "识别到本局拍前信息后，这里会显示线索排序。")
        self.display_ranks(self.log_ranks, r, historical=not self.live_record)
        if not r.get("ranking"):
            if event=="settlement":
                self.log_ranks.insert("end", "  这局已结算。用上方「查看」选择标有线索数量的时间点。")
            elif row:
                self.log_ranks.insert("end", "  当前画面没有可选线索。")
        self.tabs[4].config(text="● 自动记录" if match else "自动记录")
        self.render()

    def load_views(self):
        # Keep an explicitly chosen old snapshot stable as the file grows.
        # The first event of another match always returns to the live feed.
        pinned = self.auto if self.review.current()>0 else None
        self.history = recent_views(LOG)
        choices = ["最新记录"]
        selected = 0
        if self.history:
            current = self.history[0]
            choices[0] = "最新  ·  " + view_name(current)
            for i,old in enumerate(self.history[1:],1):
                choices.append(view_name(old))
                if (pinned and pinned.get("match_id")==old.get("match_id")
                        and pinned.get("seq")==old.get("seq") and pinned.get("ts")==old.get("ts")):
                    selected = i
        self.review.configure(values=choices,state="readonly" if len(choices)>1 else "disabled")
        self.review.current(selected)

    def poll_log(self):
        try:
            self.refresh_progress()
            self.heartbeat = collector_status(LOG.parent / "collector_status.json")
            stat = LOG.stat() if LOG.exists() else None
            log_stamp = stat and (stat.st_mtime_ns, stat.st_size)
            stamp = (log_stamp,self.heartbeat)
            if self.stamp != stamp:
                if self.stamp is None or self.log_stamp!=log_stamp:
                    self.load_views()
                    self.log_stamp = log_stamp
                self.select_view()
                self.stamp = stamp
        except (OSError, TypeError, ValueError, KeyError, AttributeError, OverflowError, IndexError):
            self.auto = self.stamp = None
            self.history = []
            self.review.configure(values=["等待读取"], state="disabled")
            self.review.current(0)
            self.live_record = False
            self.heartbeat = ("读取异常","日志暂不可用，正在重试",RED,None)
            self.log_info.config(text="日志暂不可用")
            self.log_detail.config(text="稍后自动重试。")
            self.log_ranks.delete(0, "end")
            if self.tab == 4:
                self.render()
        finally:
            self.root.after(500, self.poll_log)

    def can_leave(self):
        return self.closed or not self.snapshot or messagebox.askyesno(
            "本局还未结算", "拍前估价已经保存。跳过本局的结算记录？", parent=self.root)

    def reset(self):
        if not self.can_leave():
            return
        self.match_id = uuid.uuid4().hex
        self.snapshot = None
        self.closed = False
        self.round.current(0)
        self.pricing.current(0)
        for b in (self.grade, self.shape, self.cat):
            b.current(0)
        self.known.clear()
        self.items.clear()
        for box in (self.item_box, self.facts, self.item_price, self.item_x, self.item_y,
                    self.actual, self.bid, self.value):
            box.delete(0, "end")
        for var in (self.red, self.cells, self.spent):
            var.set("")
        for var in (*self.cats.values(), *self.grades.values()):
            var.set(False)
        self.exact.set(True)
        self.error.config(text="")
        self.clear_options()
        self.show(0)

    def close(self):
        if self.can_leave():
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    manual = Panel(window)
    manual.show(0)
    window.mainloop()
