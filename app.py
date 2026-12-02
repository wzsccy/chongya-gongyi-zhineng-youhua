"""
智能优化 GUI - 冲压工艺参数灰关联度分析
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import sys
import os
import io
import traceback
import faulthandler


def get_base_dir():
    if not getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(__file__))

    exe_dir = os.path.dirname(sys.executable)
    candidates = [exe_dir]
    parent = os.path.dirname(exe_dir)
    if os.path.basename(exe_dir).lower() == "dist":
        candidates.insert(0, parent)
    else:
        candidates.append(parent)

    for path in candidates:
        if os.path.isdir(os.path.join(path, "数据-d3plot")) or \
           os.path.exists(os.path.join(path, "工艺参数正交试验数据.xlsx")):
            return path
    return exe_dir


class TextRedirector(io.TextIOBase):
    def __init__(self, widget, log_file=None):
        self.widget = widget
        self.log_file = log_file

    def write(self, s):
        if self.log_file:
            self.log_file.write(s)
            self.log_file.flush()
        self.widget.after(0, self._append, s)
        return len(s)

    def _append(self, s):
        self.widget.configure(state="normal")
        self.widget.insert("end", s)
        self.widget.see("end")
        self.widget.configure(state="disabled")

    def flush(self):
        if self.log_file:
            self.log_file.flush()


def get_log_path(output_dir=None):
    base = output_dir or get_base_dir()
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "运行日志.txt")


class TitleBar(tk.Frame):
    """自定义标题栏，支持拖动、最小化、最大化、关闭"""
    BG = "#1a5276"
    FG = "#ffffff"
    FONT = ("Microsoft YaHei UI", 16, "bold")

    def __init__(self, master, title_text, on_close=None):
        super().__init__(master, bg=self.BG, height=42)
        self.pack_propagate(False)
        self._on_close = on_close
        self._maximized = False

        # 标题文字
        tk.Label(self, text=title_text, font=self.FONT,
                 bg=self.BG, fg=self.FG).pack(side="left", padx=12)

        # 窗口按钮
        btn_kw = dict(font=("Microsoft YaHei UI", 14), bg=self.BG, fg=self.FG,
                      bd=0, activebackground="#2471a3", activeforeground="#ffffff",
                      cursor="hand2", padx=10, pady=0)
        self.btn_min   = tk.Button(self, text="─", command=self._minimize, **btn_kw)
        self.btn_max   = tk.Button(self, text="□", command=self._maximize, **btn_kw)
        self.btn_close = tk.Button(self, text="✕", command=self._close, **btn_kw)
        self.btn_close.pack(side="right", padx=(0, 2))
        self.btn_max.pack(side="right")
        self.btn_min.pack(side="right")

        # 拖动
        self._drag_data = {"x": 0, "y": 0}
        self._restore_geom = ""
        self.bind("<ButtonPress-1>", self._start_drag)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<Double-Button-1>", self._maximize)

    def _start_drag(self, e):
        self._drag_data["x"] = e.x_root - self.master.winfo_x()
        self._drag_data["y"] = e.y_root - self.master.winfo_y()

    def _on_drag(self, e):
        x = e.x_root - self._drag_data["x"]
        y = e.y_root - self._drag_data["y"]
        self.master.geometry(f"+{x}+{y}")

    def _minimize(self):
        self.master.overrideredirect(False)
        self.master.after(10, self.master.iconify)

    def _maximize(self):
        if self._maximized:
            self.master.geometry(self._restore_geom)
            self._maximized = False
            self.btn_max.config(text="□")
        else:
            self._restore_geom = self.master.geometry()
            sw = self.master.winfo_screenwidth()
            sh = self.master.winfo_screenheight()
            self.master.geometry(f"{sw}x{sh}+0+0")
            self._maximized = True
            self.btn_max.config(text="❐")

    def _close(self):
        if self._on_close:
            self._on_close()
        else:
            self.master.destroy()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.overrideredirect(True)  # 去掉原生标题栏
        self.geometry("1100x700")
        self.configure(bg="#ffffff")
        self.resizable(True, True)

        # 恢复标题栏绑定（图标化后点击任务栏恢复）
        self.bind("<Map>", self._on_map)
        self.bind("<Unmap>", self._on_unmap)

        self._build_ui()

    def _on_map(self, e):
        """从图标恢复时恢复自定义标题栏"""
        self.overrideredirect(True)

    def _on_unmap(self, e):
        pass

    def _build_ui(self):
        pad = dict(padx=10, pady=4)
        base = get_base_dir()

        # ── 自定义标题栏 ─────────────────────────────────────
        self.title_bar = TitleBar(self, "智能优化 - 冲压工艺参数灰关联度分析",
                                  on_close=self.destroy)
        self.title_bar.pack(fill="x")

        # ── 全局字体样式 ─────────────────────────────────────
        style = ttk.Style(self)
        default_font = ("Microsoft YaHei UI", 18)
        style.configure(".", font=default_font)
        style.configure("TLabel", font=default_font)
        style.configure("TButton", font=default_font)
        style.configure("TEntry", font=("Microsoft YaHei UI", 18))
        style.configure("TLabelframe", font=default_font)
        style.configure("TLabelframe.Label", font=default_font)

        # ── 路径配置区 ──────────────────────────────────────
        frame_paths = ttk.LabelFrame(self, text="路径配置")
        frame_paths.pack(fill="x", **pad)

        # 默认 xlsx 路径
        default_xlsx = os.path.join(base, "工艺参数正交试验数据.xlsx")
        if not os.path.exists(default_xlsx):
            default_xlsx = ""

        self.var_d3plot = tk.StringVar(value=os.path.join(base, "数据-d3plot"))
        self.var_xlsx   = tk.StringVar(value=default_xlsx)
        self.var_outdir = tk.StringVar(value=os.path.join(base, "输出结果"))

        rows = [
            ("d3plot 数据根目录",  self.var_d3plot, "dir"),
            ("工艺参数表 (.xlsx)", self.var_xlsx,   "xlsx"),
            ("输出目录",           self.var_outdir, "dir"),
        ]
        entry_font = ("Microsoft YaHei UI", 16)
        for label, var, kind in rows:
            r = ttk.Frame(frame_paths)
            r.pack(fill="x", padx=8, pady=3)
            ttk.Label(r, text=label, width=20, anchor="w").pack(side="left")
            tk.Entry(r, textvariable=var, width=42, font=entry_font).pack(side="left", padx=4)
            if kind == "dir":
                cmd = lambda v=var: self._browse_dir(v)
            else:
                cmd = lambda v=var: self._browse_file(v, [("Excel文件", "*.xlsx")])
            ttk.Button(r, text="浏览…", command=cmd).pack(side="left")

        # ── 运行按钮 ────────────────────────────────────────
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 20, "bold"))
        self.btn_run = ttk.Button(self, text="▶  开始运行", command=self._run,
                                  style="Accent.TButton")
        self.btn_run.pack(pady=6)

        # ── 日志区 ──────────────────────────────────────────
        frame_log = ttk.LabelFrame(self, text="运行日志")
        frame_log.pack(fill="both", expand=True, **pad)

        self.log = tk.Text(frame_log, state="disabled", wrap="word",
                           font=("Consolas", 18), bg="#ffffff", fg="#000000")
        sb = ttk.Scrollbar(frame_log, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)

    def _browse_dir(self, var):
        init = var.get() if os.path.isdir(var.get()) else "."
        path = filedialog.askdirectory(initialdir=init)
        if path:
            var.set(path)

    def _browse_file(self, var, filetypes=None):
        init = os.path.dirname(var.get()) if var.get() else "."
        path = filedialog.askopenfilename(initialdir=init, filetypes=filetypes or [])
        if path:
            var.set(path)

    def _run(self):
        # 基本校验
        if not self.var_d3plot.get():
            messagebox.showwarning("提示", "请选择 d3plot 数据根目录")
            return
        if not self.var_xlsx.get():
            messagebox.showwarning("提示", "请选择工艺参数表 (.xlsx)")
            return
        self.btn_run.configure(state="disabled")
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        threading.Thread(target=self._run_pipeline, daemon=True).start()

    def _run_pipeline(self):
        d3plot_root = self.var_d3plot.get()
        xlsx_path   = self.var_xlsx.get()
        output_dir  = self.var_outdir.get() or None

        log_path = get_log_path(output_dir)
        log_file = open(log_path, "w", encoding="utf-8")
        faulthandler.enable(log_file, all_threads=True)
        redirector = TextRedirector(self.log, log_file)
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = redirector

        result = None
        try:
            print(f"运行日志: {log_path}")
            print(f"d3plot 数据根目录: {d3plot_root}")
            print(f"工艺参数表: {xlsx_path}")
            print(f"输出目录: {output_dir}")
            import pipeline_main
            import importlib
            importlib.reload(pipeline_main)
            result = pipeline_main.run(d3plot_root, xlsx_path, output_dir)
        except Exception as e:
            print(f"\n[错误] {e}")
            traceback.print_exc()
        finally:
            sys.stdout, sys.stderr = old_out, old_err
            try:
                faulthandler.disable()
            except Exception:
                pass
            log_file.close()
            self.after(0, self._done, result)

    def _done(self, result):
        self.btn_run.configure(state="normal")
        if result:
            messagebox.showinfo("完成", f"全流程已完成！\n\n输出目录：\n{result}")
        else:
            messagebox.showerror("失败", "运行过程中出现错误，请查看日志。")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--pipeline-extract-one":
        faulthandler.enable(all_threads=True)
        import pipeline_main
        sys.exit(pipeline_main.extract_one_cli(sys.argv[2:]))

    app = App()
    app.mainloop()
