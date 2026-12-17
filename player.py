"""Окно просмотра рассчитанной анимации поля: пуск/пауза, перемотка, экспорт в GIF."""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

MODES = ['Ez (поле)', '|Ez| (модуль)', 'Ez² (мгновенная интенсивность)',
         '⟨Ez²⟩ (усреднённая за период)']
CMAPS_SIGNED = ['RdBu_r', 'seismic', 'coolwarm', 'bwr', 'PuOr_r']
CMAPS_POS = ['inferno', 'magma', 'viridis', 'hot', 'gray']


class PlayerWindow(tk.Toplevel):
    def __init__(self, master, result):
        super().__init__(master)
        self.title('Анимация поля Ez — FDTD, TM-мода')
        self.geometry('980x800')
        self.r = result
        self.frames = result['frames']
        self.nf = len(self.frames)
        self.idx = 0
        self.playing = False
        self._job = None
        self._vmax_cache = {}

        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.im = self.ax.imshow(self.frames[0].T, origin='lower', extent=result['extent'],
                                 cmap='RdBu_r', interpolation='bilinear', aspect='equal')
        self.cbar = self.fig.colorbar(self.im, ax=self.ax, fraction=0.046, pad=0.03)
        self.outline_artists = []
        for o in result['outlines']:
            pts = np.vstack([o, o[:1]])
            self.outline_artists += self.ax.plot(pts[:, 0], pts[:, 1], color='k', lw=0.9, alpha=0.75)
        W, H = result['scene_size']
        p = result['pml_um']
        rect = Rectangle((p, p), W - 2 * p, H - 2 * p, fill=False, ls='--', lw=0.8,
                         edgecolor='gray')
        self.ax.add_patch(rect)
        self.outline_artists.append(rect)
        for x, y in result['sources']:
            self.outline_artists += self.ax.plot([x], [y], marker='*', color='lime', ms=9,
                                                 mec='k', mew=0.5)
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.set_xlabel('x, мкм')
        self.ax.set_ylabel('y, мкм')
        self.fig.tight_layout()

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self._build_controls()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.bind('<space>', lambda e: self.toggle_play())
        self.bind('<Left>', lambda e: self.step(-1))
        self.bind('<Right>', lambda e: self.step(1))
        self.bind('<Home>', lambda e: self.show(0))
        self.bind('<End>', lambda e: self.show(self.nf - 1))
        self.protocol('WM_DELETE_WINDOW', self.on_close)
        self.render()
        self.focus_set()

    # ---------------------------------------------------------------- UI
    def _build_controls(self):
        bar = ttk.Frame(self, padding=(6, 4))
        bar.pack(side=tk.BOTTOM, fill=tk.X)

        row1 = ttk.Frame(bar)
        row1.pack(fill=tk.X)
        ttk.Button(row1, text='⏮', width=4, command=lambda: self.show(0)).pack(side=tk.LEFT)
        ttk.Button(row1, text='◀', width=4, command=lambda: self.step(-1)).pack(side=tk.LEFT)
        self.play_btn = ttk.Button(row1, text='▶ Пуск', width=10, command=self.toggle_play)
        self.play_btn.pack(side=tk.LEFT, padx=2)
        ttk.Button(row1, text='▶', width=4, command=lambda: self.step(1)).pack(side=tk.LEFT)
        ttk.Button(row1, text='⏭', width=4,
                   command=lambda: self.show(self.nf - 1)).pack(side=tk.LEFT)
        self.scale = tk.Scale(row1, from_=0, to=self.nf - 1, orient=tk.HORIZONTAL,
                              showvalue=False, command=self._on_scale)
        self.scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)
        self.info = tk.StringVar()
        ttk.Label(row1, textvariable=self.info, width=36).pack(side=tk.LEFT)

        row2 = ttk.Frame(bar)
        row2.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(row2, text='Кадров/с:').pack(side=tk.LEFT)
        self.fps = tk.IntVar(value=20)
        ttk.Spinbox(row2, from_=1, to=60, width=4, textvariable=self.fps).pack(side=tk.LEFT)
        ttk.Label(row2, text='  Показ:').pack(side=tk.LEFT)
        self.mode = tk.StringVar(value=MODES[0])
        cb = ttk.Combobox(row2, values=MODES, textvariable=self.mode, state='readonly', width=30)
        cb.pack(side=tk.LEFT)
        cb.bind('<<ComboboxSelected>>', lambda e: self._on_mode())
        ttk.Label(row2, text='  Палитра:').pack(side=tk.LEFT)
        self.cmap = tk.StringVar(value=CMAPS_SIGNED[0])
        self.cmap_cb = ttk.Combobox(row2, values=CMAPS_SIGNED, textvariable=self.cmap,
                                    state='readonly', width=9)
        self.cmap_cb.pack(side=tk.LEFT)
        self.cmap_cb.bind('<<ComboboxSelected>>', lambda e: self.render())

        row3 = ttk.Frame(bar)
        row3.pack(fill=tk.X, pady=(4, 0))
        self.show_outlines = tk.BooleanVar(value=True)
        ttk.Checkbutton(row3, text='Контуры объектов', variable=self.show_outlines,
                        command=self.render).pack(side=tk.LEFT)
        self.per_frame = tk.BooleanVar(value=False)
        ttk.Checkbutton(row3, text='Нормировать каждый кадр', variable=self.per_frame,
                        command=self.render).pack(side=tk.LEFT, padx=8)
        self.loop = tk.BooleanVar(value=True)
        ttk.Checkbutton(row3, text='Зациклить', variable=self.loop).pack(side=tk.LEFT)
        ttk.Button(row3, text='Сохранить GIF…', command=self.save_gif).pack(side=tk.RIGHT)
        ttk.Label(row3, text='Пробел — пуск/пауза, ←/→ — по кадру',
                  foreground='gray').pack(side=tk.RIGHT, padx=10)

    # ------------------------------------------------------------ данные
    def _data(self, i, mode):
        f = self.frames
        if mode == 0:
            return f[i]
        if mode == 1:
            return np.abs(f[i])
        if mode == 2:
            return f[i] ** 2
        w = self.r['avg_window']
        return np.mean(f[max(0, i - w + 1):i + 1].astype(np.float64) ** 2, axis=0)

    def _global_vmax(self, mode):
        if mode not in self._vmax_cache:
            ids = np.unique(np.linspace(self.nf // 4, self.nf - 1, 16).astype(int))
            vals = np.concatenate([np.abs(self._data(i, mode)).ravel() for i in ids])
            v = float(np.percentile(vals, 99.7)) if vals.size else 1.0
            self._vmax_cache[mode] = v if v > 0 else 1e-12
        return self._vmax_cache[mode]

    # --------------------------------------------------------- отрисовка
    def _on_mode(self):
        signed = MODES.index(self.mode.get()) == 0
        values = CMAPS_SIGNED if signed else CMAPS_POS
        self.cmap_cb.configure(values=values)
        if self.cmap.get() not in values:
            self.cmap.set(values[0])
        self.render()

    def render(self):
        i = self.idx
        mode = MODES.index(self.mode.get())
        data = self._data(i, mode)
        if self.per_frame.get():
            v = float(np.percentile(np.abs(data), 99.7)) or 1e-12
        else:
            v = self._global_vmax(mode)
        self.im.set_data(data.T)
        self.im.set_cmap(self.cmap.get())
        self.im.set_clim(-v if mode == 0 else 0.0, v)
        for a in self.outline_artists:
            a.set_visible(self.show_outlines.get())
        step = int(self.r['steps'][i])
        t_fs = step * self.r['dt_fs']
        self.ax.set_title(f'Шаг {step},  t = {t_fs:.2f} фс')
        self.info.set(f'Кадр {i + 1} / {self.nf}   (шаг {step}, t = {t_fs:.1f} фс)')
        self.canvas.draw_idle()

    def show(self, i):
        i = int(np.clip(i, 0, self.nf - 1))
        self.idx = i
        self.scale.set(i)
        self.render()

    def step(self, d):
        self.pause()
        self.show(self.idx + d)

    def _on_scale(self, value):
        i = int(float(value))
        if i != self.idx:
            self.idx = i
            self.render()

    # -------------------------------------------------------- воспроизведение
    def toggle_play(self):
        if self.playing:
            self.pause()
        else:
            if self.idx >= self.nf - 1:
                self.show(0)
            self.playing = True
            self.play_btn.configure(text='❚❚ Пауза')
            self._tick()

    def pause(self):
        self.playing = False
        self.play_btn.configure(text='▶ Пуск')
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None

    def _tick(self):
        self._job = None
        if not self.playing:
            return
        i = self.idx + 1
        if i >= self.nf:
            if self.loop.get():
                i = 0
            else:
                self.pause()
                return
        self.show(i)
        try:
            fps = max(1, min(60, int(self.fps.get())))
        except (tk.TclError, ValueError):
            fps = 20
        self._job = self.after(int(1000 / fps), self._tick)

    # -------------------------------------------------------------- экспорт
    def save_gif(self):
        from matplotlib.animation import PillowWriter
        self.pause()
        path = filedialog.asksaveasfilename(parent=self, defaultextension='.gif',
                                            filetypes=[('GIF', '*.gif')],
                                            title='Сохранить анимацию')
        if not path:
            return
        stride = max(1, int(np.ceil(self.nf / 300)))
        try:
            fps = max(1, min(60, int(self.fps.get())))
        except (tk.TclError, ValueError):
            fps = 20
        keep = self.idx
        try:
            writer = PillowWriter(fps=fps)
            with writer.saving(self.fig, path, dpi=80):
                ids = range(0, self.nf, stride)
                for n, i in enumerate(ids):
                    self.idx = i
                    self.render()
                    writer.grab_frame()
                    if n % 10 == 0:
                        self.title(f'Сохранение GIF… {100 * n // len(ids)}%')
                        self.update()
        except Exception as e:  # noqa: BLE001
            messagebox.showerror('Ошибка', f'Не удалось сохранить GIF:\n{e}', parent=self)
            return
        finally:
            self.title('Анимация поля Ez — FDTD, TM-мода')
            self.show(keep)
        messagebox.showinfo('Готово', f'Анимация сохранена:\n{path}', parent=self)

    def on_close(self):
        self.pause()
        self.destroy()
