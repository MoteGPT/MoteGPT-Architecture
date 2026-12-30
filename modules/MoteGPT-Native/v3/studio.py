"""MoteV3 Plus desktop demo. Text stays local. No server and no user code execution."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog
from concurrent.futures import ThreadPoolExecutor
import time, random, os
from .evidence import read_file
from .cli import local_path

ROOT = Path(__file__).resolve().parents[1]
BG = "#101521"
PANEL = "#1b2334"
WHITE = "#edf3ff"
MUTED = "#a9b8d2"
MINT = "#64e5bd"


def demo():
    rng = random.Random(4928)
    return "\n".join(
        f"Посылка PX-{i} | сектор: {rng.choice(['Омега', 'Север', 'Каскад', 'Восток'])} | код: {rng.randint(10000, 99999)}."
        for i in range(1000, 6000)
    )


def label(box, text, size=11, color=WHITE, bold=False, **kwargs):
    return tk.Label(
        box,
        text=text,
        bg=box.cget("bg"),
        fg=color,
        font=("Segoe UI", size, "bold" if bold else "normal"),
        anchor="w",
        **kwargs,
    )


def button(box, text, fn, primary=False):
    return tk.Button(
        box,
        text=text,
        command=fn,
        bg=MINT if primary else "#293852",
        fg=BG if primary else WHITE,
        activebackground="#89caff",
        activeforeground=BG,
        bd=0,
        padx=14,
        pady=8,
        cursor="hand2",
        font=("Segoe UI", 10, "bold"),
    )


class Studio:
    def __init__(self, root):
        self.root = root
        root.title("MoteGPT   /   V3 Plus")
        root.geometry("1060x735")
        root.minsize(800, 620)
        root.configure(bg=BG)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.expert = None
        self.busy = False
        self.source = ""
        self.generation = 0
        head = tk.Frame(root, bg=BG)
        head.pack(fill="x", padx=26, pady=(16, 14))
        label(head, "MoteGPT", 22, WHITE, True).pack(side="left")
        label(head, "  V3 PLUS", 12, MINT, True).pack(side="left")
        button(head, "Результаты тестов", self.report).pack(side="right")
        label(head, "●   Локально     ", 10, MINT).pack(side="right")
        query = tk.Frame(root, bg=PANEL, padx=20, pady=15)
        query.pack(fill="x", padx=26)
        label(
            query, "Задай вопрос по одной записи или введи выражение Python", 11, MUTED
        ).pack(fill="x")
        bar = tk.Frame(query, bg=PANEL)
        bar.pack(fill="x", pady=(10, 8))
        self.go = button(bar, "Запустить  →", self.submit, True)
        self.go.pack(side="right", padx=(10, 0))
        self.entry = tk.Entry(
            bar,
            bg=BG,
            fg=WHITE,
            font=("Segoe UI", 13),
            relief="flat",
            insertbackground=MINT,
        )
        self.entry.pack(side="left", fill="both", expand=True, ipadx=8)
        self.entry.bind("<Return>", lambda e: self.submit())
        examples = tk.Frame(query, bg=PANEL)
        examples.pack(fill="x")
        for title, q in [
            ("Поиск кода", "Какой код у посылки PX-4478?"),
            ("Текстовое поле", "Сектор PX-3204?"),
            ("Сортировка", "print(sorted([-1002, 87, 10, -1001, 32])[1])"),
            ("Срез строки", "print('MoteGPT'[::-1])"),
        ]:
            button(examples, title, lambda q=q: self.ask(q)).pack(
                side="left", padx=(0, 6)
            )
        answer = tk.Frame(root, bg=BG)
        answer.pack(fill="x", padx=26, pady=(12, 6))
        self.mode = label(answer, "ОТВЕТ", 10, MINT, True)
        self.mode.pack(fill="x")
        self.result = tk.Text(
            answer,
            height=2,
            bg=BG,
            fg=WHITE,
            bd=0,
            wrap="word",
            font=("Segoe UI", 15, "bold"),
            state="disabled",
        )
        self.result.pack(fill="x", pady=4)
        panel = tk.Frame(root, bg=PANEL, padx=16, pady=14)
        panel.pack(fill="both", expand=True, padx=26, pady=(0, 10))
        nav = tk.Frame(panel, bg=PANEL)
        nav.pack(fill="x")
        button(nav, "Открыть TXT", self.open).pack(side="right")
        button(nav, "Демо", self.reset).pack(side="right", padx=8)
        self.name = label(nav, "", 11, WHITE, True)
        self.name.pack(side="left", fill="x", expand=True)
        scroll = tk.Scrollbar(panel)
        scroll.pack(side="right", fill="y", pady=(10, 0))
        self.text = tk.Text(
            panel,
            bg=PANEL,
            fg=MUTED,
            font=("Consolas", 11),
            wrap="none",
            height=8,
            relief="flat",
            yscrollcommand=scroll.set,
            spacing1=3,
        )
        self.text.pack(fill="both", expand=True, pady=(10, 0))
        self.text.tag_configure("selected", background=MINT, foreground=BG)
        scroll.config(command=self.text.yview)
        label(
            root,
            "Одна запись на строку  ·  Один ID и поле  ·  UTF-8 до 6 МиБ  ·  Python только из разрешённого подмножества",
            10,
            MUTED,
        ).pack(fill="x", padx=26, pady=(0, 15))
        self.reset()
        self.entry.focus_set()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def report(self):
        os.startfile(str(ROOT / "runs/experts19"))

    def display(self, mode, answer):
        self.mode.config(text=mode)
        self.result.config(state="normal")
        self.result.delete("1.0", "end")
        self.result.insert("1.0", answer)
        self.result.config(state="disabled")

    def load(self, text, name):
        self.generation += 1
        self.source = text.replace("\r\n", "\n").replace("\r", "\n")
        self.text.config(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", self.source)
        self.text.config(state="disabled")
        self.name.config(
            text=f"{name[:42]}    /    {len(self.source.splitlines()):,} строк"
        )
        self.display("ДОКУМЕНТ ОТКРЫТ", "Укажи поле и идентификатор.")
        self.entry.delete(0, "end")

    def reset(self):
        if self.busy:
            return
        self.load(demo(), "Демо · Журнал посылок")
        self.ask("Какой код у посылки PX-4478?")

    def open(self):
        if self.busy:
            return
        p = filedialog.askopenfilename(
            filetypes=[("Текст", "*.txt *.md *.csv *.log"), ("Все файлы", "*.*")]
        )
        if p:
            try:
                self.load(read_file(local_path(p)), Path(p).name)
            except (OSError, ValueError) as err:
                self.display("ОШИБКА", str(err))

    def ask(self, q):
        if self.busy:
            return
        self.entry.delete(0, "end")
        self.entry.insert(0, q)
        self.submit()

    def infer(self, q, source):
        if self.expert is None:
            import torch
            from .experts import Experts

            torch.set_num_threads(2)
            self.expert = Experts()
        t = time.perf_counter()
        answer = self.expert.compute(q)
        line = 0
        if answer:
            mode, value = answer
        else:
            z = self.expert.lookup(source, q)
            line = z.line
            mode = f"Нейросеть · строка {line}" if line else "Документ"
            if z.status == "table":
                mode = f"Таблица · строка {line}"
            value = z.answer or {
                "absent_key": "Идентификатор не найден.",
                "ambiguous": "Неоднозначный запрос или повторяющийся идентификатор.",
                "missing_field": "Поле не найдено в этой записи.",
            }.get(z.status, "Не удалось проверить ответ. Укажи одно поле и один ID.")
        return mode + f"    /    {(time.perf_counter() - t) * 1000:.1f} мс", value, line

    def submit(self):
        if self.busy:
            return
        q = self.entry.get().strip()
        if not q:
            return
        self.busy = True
        self.go.config(state="disabled")
        self.entry.config(state="readonly")
        self.display("ОБРАБОТКА", "Проверяю…")
        self.text.tag_remove("selected", "1.0", "end")
        future = self.worker.submit(self.infer, q, self.source)

        def finish():
            if not future.done():
                self.root.after(40, finish)
                return
            self.busy = False
            self.go.config(state="normal")
            self.entry.config(state="normal")
            try:
                mode, value, line = future.result()
                self.display(mode, value)
                if line:
                    self.text.tag_add("selected", f"{line}.0", f"{line}.end")
                    self.text.see(f"{line}.0")
            except Exception as exc:
                self.display("ОШИБКА", str(exc))

        finish()


if __name__ == "__main__":
    root = tk.Tk()
    Studio(root)
    root.mainloop()
