"""
2D FDTD-моделирование распространения света (TM-мода) с граничным условием PML.

Запуск:  python main.py
"""
import copy
import math
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, Polygon as MplPolygon, Rectangle  # noqa: E402

from scene import (C, LINE_SOURCES, PARAM_SPECS, REGION_TYPES, SOURCE_TYPES,  # noqa: E402
                   TYPE_NAMES, Scene, SceneObject, example_scene, format_points, hit_test,
                   region_outline, source_segment)
from logic import (HELP_TEXT, apply_params, fmt, large_grid_message, low_ppw_message,  # noqa: E402
                   make_result, memory_message, object_info, parse_props, parse_scene_fields,
                   parse_sim_params, sim_summary, sim_summary_text)
from solver import FDTDSolver, SimulationError  # noqa: E402
from player import PlayerWindow  # noqa: E402


class EditorApp:
    def __init__(self, root):
        self.root = root
        root.title('FDTD 2D (TM-мода, PML) — редактор сцены')
        root.geometry('1320x820')
        root.minsize(1000, 640)

        self.scene = example_scene()
        self.selected = None
        self.mode = 'select'
        self.poly_pts = []
        self.poly_cursor = None
        self.drag = None
        self.running = False
        self.sim = None
        self.last_result = None
        self.prop_vars = {}
        self._view_for = None

        self._build_menu()
        self._build_ui()
        self.load_scene_fields()
        self.refresh_list()
        self.build_props()
        self.redraw()
        self.update_sim_info()

    # ================================================================ UI
    def _build_menu(self):
        m = tk.Menu(self.root)
        fm = tk.Menu(m, tearoff=False)
        fm.add_command(label='Новая сцена', command=self.new_scene)
        fm.add_command(label='Пример сцены', command=self.load_example)
        fm.add_separator()
        fm.add_command(label='Открыть…', command=self.open_scene)
        fm.add_command(label='Сохранить…', command=self.save_scene)
        fm.add_separator()
        fm.add_command(label='Выход', command=self.root.destroy)
        m.add_cascade(label='Файл', menu=fm)
        hm = tk.Menu(m, tearoff=False)
        hm.add_command(label='Управление',
                       command=lambda: messagebox.showinfo('Справка', HELP_TEXT))
        m.add_cascade(label='Справка', menu=hm)
        self.root.config(menu=m)

    def _build_ui(self):
        self.status = tk.StringVar(value='Готово')
        ttk.Label(self.root, textvariable=self.status, relief=tk.SUNKEN, anchor=tk.W,
                  padding=(6, 2)).pack(side=tk.BOTTOM, fill=tk.X)

        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)
        left = ttk.Frame(paned)
        right = ttk.Frame(paned, width=400)
        paned.add(left, weight=1)
        paned.add(right, weight=0)

        # --- холст сцены
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.toolbar = NavigationToolbar2Tk(self.canvas, left, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect('button_press_event', self.on_press)
        self.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.canvas.mpl_connect('button_release_event', self.on_release)
        self.canvas.mpl_connect('key_press_event', self.on_key)

        # --- правая панель
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.tab_scene = ttk.Frame(self.nb, padding=8)
        self.tab_objects = ttk.Frame(self.nb, padding=8)
        self.tab_sim = ttk.Frame(self.nb, padding=8)
        self.nb.add(self.tab_scene, text='Сцена')
        self.nb.add(self.tab_objects, text='Объекты')
        self.nb.add(self.tab_sim, text='Расчёт')
        self._build_scene_tab()
        self._build_objects_tab()
        self._build_sim_tab()

    def _build_scene_tab(self):
        f = self.tab_scene
        box = ttk.LabelFrame(f, text='Параметры сцены', padding=6)
        box.pack(fill=tk.X)
        self.scene_vars = {}
        rows = [('width', 'Ширина, мкм'), ('height', 'Высота, мкм'),
                ('resolution', 'Разрешение, ячеек/мкм'), ('pml', 'Толщина PML, ячеек'),
                ('eps_bg', 'ε фоновой среды')]
        for r, (k, lbl) in enumerate(rows):
            ttk.Label(box, text=lbl).grid(row=r, column=0, sticky=tk.W, pady=1)
            var = tk.StringVar()
            e = ttk.Entry(box, textvariable=var, width=12)
            e.grid(row=r, column=1, sticky=tk.EW, pady=1)
            e.bind('<Return>', lambda ev: self.apply_scene())
            self.scene_vars[k] = var
        box.columnconfigure(1, weight=1)
        ttk.Button(box, text='Применить', command=self.apply_scene).grid(
            row=len(rows), column=0, columnspan=2, sticky=tk.EW, pady=(6, 0))
        self.grid_info = tk.StringVar()
        ttk.Label(box, textvariable=self.grid_info, foreground='#444', wraplength=340,
                  justify=tk.LEFT).grid(row=len(rows) + 1, column=0, columnspan=2,
                                        sticky=tk.W, pady=(6, 0))

        src = ttk.LabelFrame(f, text='Добавить источник излучения', padding=6)
        src.pack(fill=tk.X, pady=(10, 0))
        self.src_choice = tk.StringVar(value=list(SOURCE_TYPES.values())[0])
        ttk.Combobox(src, values=list(SOURCE_TYPES.values()), textvariable=self.src_choice,
                     state='readonly').pack(fill=tk.X)
        ttk.Button(src, text='Добавить источник', command=self.add_source).pack(
            fill=tk.X, pady=(4, 0))

        reg = ttk.LabelFrame(f, text='Добавить область с оптической средой', padding=6)
        reg.pack(fill=tk.X, pady=(10, 0))
        self.reg_choice = tk.StringVar(value=list(REGION_TYPES.values())[0])
        ttk.Combobox(reg, values=list(REGION_TYPES.values()), textvariable=self.reg_choice,
                     state='readonly').pack(fill=tk.X)
        ttk.Button(reg, text='Добавить область', command=self.add_region).pack(
            fill=tk.X, pady=(4, 0))
        ttk.Label(reg, text='Многоугольник рисуется щелчками по сцене; двойной щелчок, '
                            'правая кнопка или Enter — замкнуть, Esc — отменить.',
                  foreground='gray', wraplength=340, justify=tk.LEFT).pack(fill=tk.X,
                                                                         pady=(4, 0))
        ttk.Label(f, text='Новые объекты появляются в центре сцены — перетащите их мышью.',
                  foreground='gray', wraplength=340, justify=tk.LEFT).pack(fill=tk.X,
                                                                         pady=(10, 0))

    def _build_objects_tab(self):
        f = self.tab_objects
        lf = ttk.Frame(f)
        lf.pack(fill=tk.X)
        self.listbox = tk.Listbox(lf, height=9, exportselection=False, activestyle='none')
        sb = ttk.Scrollbar(lf, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.LEFT, fill=tk.Y)
        self.listbox.bind('<<ListboxSelect>>', self.on_list_select)
        bf = ttk.Frame(f)
        bf.pack(fill=tk.X, pady=4)
        for text, cmd in [('Удалить', self.delete_selected), ('Копия', self.duplicate_selected),
                          ('Выше', lambda: self.move_in_list(-1)),
                          ('Ниже', lambda: self.move_in_list(1))]:
            ttk.Button(bf, text=text, command=cmd, width=9).pack(side=tk.LEFT, expand=True,
                                                                 fill=tk.X, padx=1)
        self.props_box = ttk.LabelFrame(f, text='Свойства выбранного объекта', padding=6)
        self.props_box.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.props_inner = ttk.Frame(self.props_box)
        self.props_inner.pack(fill=tk.BOTH, expand=True)

    def _build_sim_tab(self):
        f = self.tab_sim
        box = ttk.LabelFrame(f, text='Параметры расчёта', padding=6)
        box.pack(fill=tk.X)
        self.steps_var = tk.StringVar(value='1200')
        self.every_var = tk.StringVar(value='4')
        ttk.Label(box, text='Число шагов по времени').grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(box, textvariable=self.steps_var, width=10).grid(row=0, column=1, sticky=tk.EW)
        ttk.Label(box, text='Сохранять каждый N-й шаг').grid(row=1, column=0, sticky=tk.W)
        ttk.Entry(box, textvariable=self.every_var, width=10).grid(row=1, column=1, sticky=tk.EW)
        box.columnconfigure(1, weight=1)
        self.steps_var.trace_add('write', lambda *a: self.update_sim_info())
        self.every_var.trace_add('write', lambda *a: self.update_sim_info())
        self.sim_info = tk.StringVar()
        ttk.Label(box, textvariable=self.sim_info, foreground='#444', wraplength=340,
                  justify=tk.LEFT).grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(6, 0))

        bf = ttk.Frame(f)
        bf.pack(fill=tk.X, pady=8)
        self.run_btn = ttk.Button(bf, text='▶ Рассчитать', command=self.run_simulation)
        self.run_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        self.stop_btn = ttk.Button(bf, text='■ Остановить', command=self.stop_simulation,
                                   state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        self.progress = ttk.Progressbar(f, mode='determinate')
        self.progress.pack(fill=tk.X)
        self.sim_status = tk.StringVar(value='')
        ttk.Label(f, textvariable=self.sim_status, wraplength=340).pack(fill=tk.X, pady=4)
        self.reopen_btn = ttk.Button(f, text='Открыть последнюю анимацию',
                                     command=self.reopen_result, state=tk.DISABLED)
        self.reopen_btn.pack(fill=tk.X)

    # =========================================================== сцена
    def load_scene_fields(self):
        sc = self.scene
        for k in ('width', 'height', 'resolution', 'pml', 'eps_bg'):
            self.scene_vars[k].set(fmt(getattr(sc, k)))
        nx, ny = sc.grid_shape()
        self.grid_info.set(f'Сетка: {nx} × {ny} узлов, dx = {sc.dx * 1000:.4g} нм, '
                           f'dt = {sc.dx / (2 * C) * 1000:.4g} фс.\n'
                           f'PML: {sc.pml_um:.3g} мкм с каждой стороны.')

    def apply_scene(self):
        try:
            v = parse_scene_fields({k: var.get() for k, var in self.scene_vars.items()})
            nx = round(v['width'] * v['resolution']) + 1
            ny = round(v['height'] * v['resolution']) + 1
            warn = large_grid_message(nx, ny)
            if warn and not messagebox.askyesno('Большая сетка', warn):
                return
        except ValueError as e:
            messagebox.showerror('Ошибка', str(e))
            return
        sc = self.scene
        sc.width, sc.height, sc.resolution = v['width'], v['height'], v['resolution']
        sc.pml, sc.eps_bg = int(v['pml']), v['eps_bg']
        self.load_scene_fields()
        self.redraw()
        self.update_sim_info()
        self.status.set('Параметры сцены применены')

    def set_scene(self, scene):
        self.cancel_polygon()
        self.scene = scene
        self.selected = None
        self.load_scene_fields()
        self.refresh_list()
        self.build_props()
        self.redraw()
        self.update_sim_info()

    def new_scene(self):
        sc = self.scene
        self.set_scene(Scene(sc.width, sc.height, sc.resolution, sc.pml, sc.eps_bg))

    def load_example(self):
        self.set_scene(example_scene())

    def open_scene(self):
        path = filedialog.askopenfilename(filetypes=[('Сцена FDTD', '*.json'), ('Все', '*.*')])
        if not path:
            return
        try:
            self.set_scene(Scene.load(path))
            self.status.set(f'Загружено: {path}')
        except Exception as e:  # noqa: BLE001
            messagebox.showerror('Ошибка', f'Не удалось открыть файл:\n{e}')

    def save_scene(self):
        path = filedialog.asksaveasfilename(defaultextension='.json',
                                            filetypes=[('Сцена FDTD', '*.json')])
        if not path:
            return
        try:
            self.scene.save(path)
            self.status.set(f'Сохранено: {path}')
        except OSError as e:
            messagebox.showerror('Ошибка', f'Не удалось сохранить файл:\n{e}')

    # ========================================================= объекты
    def _key_by_name(self, mapping, name):
        return next(k for k, v in mapping.items() if v == name)

    def add_source(self):
        otype = self._key_by_name(SOURCE_TYPES, self.src_choice.get())
        obj = SceneObject(otype, self.scene.default_params(otype))
        self.scene.objects.append(obj)
        self.after_objects_changed(select=obj)
        self.status.set(f'Добавлен источник: {TYPE_NAMES[otype]}')

    def add_region(self):
        otype = self._key_by_name(REGION_TYPES, self.reg_choice.get())
        if otype == 'polygon':
            self.mode = 'polygon'
            self.poly_pts = []
            self.status.set('Рисование многоугольника: щёлкайте по сцене. Двойной щелчок / '
                            'правая кнопка / Enter — замкнуть, Esc — отменить.')
            self.canvas.get_tk_widget().focus_set()
            return
        obj = SceneObject(otype, self.scene.default_params(otype))
        self.insert_region(obj)
        self.status.set(f'Добавлена область: {TYPE_NAMES[otype]}')

    def insert_region(self, obj):
        # области вставляются перед источниками, чтобы список был упорядоченным
        objs = self.scene.objects
        pos = next((i for i, o in enumerate(objs) if o.is_source), len(objs))
        objs.insert(pos, obj)
        self.after_objects_changed(select=obj)

    def finish_polygon(self):
        if len(self.poly_pts) < 3:
            self.status.set('Нужно минимум 3 вершины')
            return
        obj = SceneObject('polygon', dict(n=1.5, kappa=0.0, points=[list(p) for p in self.poly_pts], disp=0.0))
        self.mode = 'select'
        self.poly_pts = []
        self.poly_cursor = None
        self.insert_region(obj)
        self.status.set('Многоугольник добавлен')

    def cancel_polygon(self):
        if self.mode == 'polygon':
            self.mode = 'select'
            self.poly_pts = []
            self.poly_cursor = None
            self.redraw()
            self.status.set('Рисование отменено')

    def after_objects_changed(self, select=None):
        if select is not None:
            self.selected = select
        if self.selected not in self.scene.objects:
            self.selected = None
        self.refresh_list()
        self.build_props()
        self.redraw()
        self.update_sim_info()

    def refresh_list(self):
        self.listbox.delete(0, tk.END)
        for i, o in enumerate(self.scene.objects):
            self.listbox.insert(tk.END, f'{i + 1}. {o.label()}')
            self.listbox.itemconfigure(i, foreground='#b00' if o.is_source else '#004')
        if self.selected in self.scene.objects:
            i = self.scene.objects.index(self.selected)
            self.listbox.selection_set(i)
            self.listbox.see(i)

    def on_list_select(self, _ev=None):
        sel = self.listbox.curselection()
        self.selected = self.scene.objects[sel[0]] if sel else None
        self.build_props()
        self.redraw()

    def select(self, obj):
        self.selected = obj
        self.listbox.selection_clear(0, tk.END)
        if obj is not None:
            i = self.scene.objects.index(obj)
            self.listbox.selection_set(i)
            self.listbox.see(i)
            self.nb.select(self.tab_objects)
        self.build_props()
        self.redraw()

    def delete_selected(self):
        if self.selected is None:
            return
        self.scene.objects.remove(self.selected)
        self.selected = None
        self.after_objects_changed()

    def duplicate_selected(self):
        if self.selected is None:
            return
        obj = self.selected.copy()
        d = 0.05 * min(self.scene.width, self.scene.height)
        obj.move(d, -d)
        objs = self.scene.objects
        objs.insert(objs.index(self.selected) + 1, obj)
        self.after_objects_changed(select=obj)

    def move_in_list(self, delta):
        if self.selected is None:
            return
        objs = self.scene.objects
        i = objs.index(self.selected)
        j = i + delta
        if 0 <= j < len(objs):
            objs[i], objs[j] = objs[j], objs[i]
            self.after_objects_changed()

    # ------------------------------------------------------ свойства
    def build_props(self):
        for w in self.props_inner.winfo_children():
            w.destroy()
        self.prop_vars = {}
        obj = self.selected
        if obj is None:
            ttk.Label(self.props_inner, text='Объект не выбран.\nЩёлкните по объекту на '
                                             'сцене или в списке.',
                      foreground='gray').grid(row=0, column=0, sticky=tk.W)
            return
        ttk.Label(self.props_inner, text=TYPE_NAMES[obj.type],
                  font=('TkDefaultFont', 10, 'bold')).grid(row=0, column=0, columnspan=2,
                                                           sticky=tk.W, pady=(0, 4))
        r = 1
        for key, label, typ in PARAM_SPECS[obj.type]:
            ttk.Label(self.props_inner, text=label, wraplength=200).grid(
                row=r, column=0, sticky=tk.W, pady=1)
            if typ == 'bool':
                var = tk.BooleanVar(value=bool(obj.get(key)))
                ttk.Checkbutton(self.props_inner, variable=var).grid(row=r, column=1,
                                                                     sticky=tk.W)
            elif typ == 'points':
                var = tk.Text(self.props_inner, width=18, height=7, font=('Consolas', 9))
                var.insert('1.0', format_points(obj.params['points']))
                var.grid(row=r, column=1, sticky=tk.EW, pady=1)
            else:
                var = tk.StringVar(value=str(int(obj.get(key))) if typ == 'int'
                                   else fmt(obj.get(key)))
                e = ttk.Entry(self.props_inner, textvariable=var, width=12)
                e.grid(row=r, column=1, sticky=tk.EW, pady=1)
                e.bind('<Return>', lambda ev: self.apply_props())
            self.prop_vars[key] = (typ, var)
            r += 1
        self.props_inner.columnconfigure(1, weight=1)
        ttk.Button(self.props_inner, text='Применить', command=self.apply_props).grid(
            row=r, column=0, columnspan=2, sticky=tk.EW, pady=(8, 2))
        info = object_info(self.scene, obj)
        if info:
            ttk.Label(self.props_inner, text=info, foreground='#444', wraplength=340,
                      justify=tk.LEFT).grid(row=r + 1, column=0, columnspan=2, sticky=tk.W)

    def apply_props(self):
        obj = self.selected
        if obj is None:
            return
        raw = {}
        for key, (typ, var) in self.prop_vars.items():
            raw[key] = (typ, var.get('1.0', tk.END) if typ == 'points' else var.get())
        try:
            new = parse_props(obj.type, raw)
        except ValueError as e:
            messagebox.showerror('Ошибка', str(e))
            return
        apply_params(obj, new, raw_x=raw.get('x', (None, None))[1],
                     raw_y=raw.get('y', (None, None))[1])
        self.after_objects_changed()
        self.status.set('Свойства объекта применены')

    # ========================================================= отрисовка
    def redraw(self):
        ax = self.ax
        sc = self.scene
        W, H = sc.width, sc.height
        keep_view = self._view_for == (W, H)
        if keep_view:
            xl, yl = ax.get_xlim(), ax.get_ylim()
        ax.clear()
        regions = sc.regions
        eps_max = max([sc.eps_bg] + [o.params['n'] ** 2 for o in regions] + [1.5])
        norm = Normalize(1.0, eps_max)
        cmap = matplotlib.colormaps['Blues']

        ax.add_patch(Rectangle((0, 0), W, H, facecolor=cmap(0.05 + 0.6 * norm(sc.eps_bg)),
                               edgecolor='k', lw=1.2, zorder=0))
        for obj in regions:
            sel = obj is self.selected
            out = region_outline(obj)
            ax.add_patch(MplPolygon(out, closed=True, zorder=1,
                                    facecolor=cmap(0.2 + 0.7 * norm(obj.params['n'] ** 2)),
                                    alpha=0.8, edgecolor='#00c000' if sel else '#123',
                                    lw=2.5 if sel else 1.0))
            x, y = obj.position()
            ax.text(x, y, f'{obj.params["n"]:g}+{obj.params["kappa"]:g}i', ha='center', va='center', fontsize=8,
                    color='k', zorder=2)

        p = sc.pml_um
        if p > 0:
            kw = dict(facecolor=(0.5, 0.5, 0.5, 0.18), edgecolor='none', hatch='///', zorder=3)
            for r in [(0, 0, W, p), (0, H - p, W, p), (0, p, p, H - 2 * p),
                      (W - p, p, p, H - 2 * p)]:
                ax.add_patch(Rectangle(r[:2], r[2], r[3], **kw))
            ax.add_patch(Rectangle((p, p), W - 2 * p, H - 2 * p, fill=False, ls='--',
                                   edgecolor='gray', lw=0.8, zorder=3))
            ax.text(p / 2, H - p / 2, 'PML', fontsize=7, color='#555', ha='left',
                    va='center', zorder=3)

        span = max(W, H)
        for i, obj in enumerate(sc.objects):
            if obj.is_source:
                self._draw_source(obj, i + 1, span)

        if self.mode == 'polygon' and self.poly_pts:
            pts = list(self.poly_pts) + ([self.poly_cursor] if self.poly_cursor else [])
            arr = np.array(pts)
            ax.plot(arr[:, 0], arr[:, 1], '--o', color='#e07000', ms=4, lw=1.5, zorder=6)

        ax.set_aspect('equal')
        if keep_view:
            ax.set_xlim(xl)
            ax.set_ylim(yl)
        else:
            m = 0.02 * span
            ax.set_xlim(-m, W + m)
            ax.set_ylim(-m, H + m)
            self._view_for = (W, H)
        nx, ny = sc.grid_shape()
        ax.set_title(f'Сцена {W:g} × {H:g} мкм   (сетка {nx} × {ny})', fontsize=10)
        ax.set_xlabel('x, мкм')
        ax.set_ylabel('y, мкм')
        self.canvas.draw_idle()

    def _draw_source(self, obj, num, span):
        ax = self.ax
        sel = obj is self.selected
        col = '#00c000' if sel else ('#ff8c00' if obj.type == 'white' else '#d62728')
        x, y = obj.position()
        p = obj.params
        z = 5
        if obj.type in LINE_SOURCES:
            (x1, y1), (x2, y2) = source_segment(obj)
            ax.plot([x1, x2], [y1, y2], color=col, lw=4 if obj.type == 'beam' else 2.5,
                    solid_capstyle='butt', zorder=z)
            a = math.radians(p['angle'])
            L = 0.08 * span
            ax.annotate('', xy=(x + L * math.cos(a), y + L * math.sin(a)), xytext=(x, y),
                        arrowprops=dict(arrowstyle='-|>', color=col, lw=2), zorder=z)
            if obj.type == 'beam' and p['focus'] > 0:
                fx, fy = x + p['focus'] * math.cos(a), y + p['focus'] * math.sin(a)
                ax.plot([fx], [fy], 'x', color=col, ms=9, mew=2, zorder=z)
                ax.plot([x1, fx, x2], [y1, fy, y2], ':', color=col, lw=1, zorder=z)
        elif obj.type == 'point':
            if p['radius'] > 0:
                ax.add_patch(Circle((x, y), p['radius'], fill=False, ls='--', edgecolor=col,
                                    lw=1.5, zorder=z))
        elif obj.type == 'dipole':
            a = math.radians(p['angle'])
            L = max(p['length'], 0.05 * span) / 2
            ax.annotate('', xy=(x + L * math.cos(a), y + L * math.sin(a)),
                        xytext=(x - L * math.cos(a), y - L * math.sin(a)),
                        arrowprops=dict(arrowstyle='-|>', color=col, lw=2.5), zorder=z)
        ax.plot([x], [y], marker='*' if obj.type == 'point' else 'o', color=col,
                ms=12 if obj.type == 'point' else 6, mec='k', mew=0.6, zorder=z + 1)
        ax.text(x, y, f'  {num}', color=col, fontsize=8, fontweight='bold', va='bottom',
                zorder=z + 1)

    # ============================================================ мышь
    def _toolbar_busy(self):
        return bool(getattr(self.toolbar, 'mode', ''))

    def pick(self, x, y):
        tol = 0.012 * (self.ax.get_xlim()[1] - self.ax.get_xlim()[0])
        for obj in reversed(self.scene.sources):
            if hit_test(obj, x, y, tol):
                return obj
        for obj in reversed(self.scene.regions):
            if hit_test(obj, x, y, tol):
                return obj
        return None

    def on_press(self, ev):
        if self._toolbar_busy() or ev.inaxes is not self.ax or ev.xdata is None:
            return
        self.canvas.get_tk_widget().focus_set()
        x, y = ev.xdata, ev.ydata
        if self.mode == 'polygon':
            if ev.button == 3 or ev.dblclick:
                self.finish_polygon()
            elif ev.button == 1:
                self.poly_pts.append((x, y))
                self.redraw()
            return
        if ev.button != 1:
            return
        obj = self.pick(x, y)
        if obj is not self.selected:
            self.select(obj)
        if obj is not None:
            self.drag = dict(obj=obj, x0=x, y0=y, orig=copy.deepcopy(obj.params), moved=False)

    def on_motion(self, ev):
        if ev.inaxes is not self.ax or ev.xdata is None:
            return
        x, y = ev.xdata, ev.ydata
        if self.mode != 'polygon' and not self.drag:
            self.status.set(f'x = {x:.3f} мкм,  y = {y:.3f} мкм')
        if self.drag:
            d = self.drag
            d['obj'].params = copy.deepcopy(d['orig'])
            d['obj'].move(x - d['x0'], y - d['y0'])
            d['moved'] = True
            self.redraw()
        elif self.mode == 'polygon' and self.poly_pts:
            self.poly_cursor = (x, y)
            self.redraw()

    def on_release(self, _ev):
        if self.drag:
            moved = self.drag['moved']
            self.drag = None
            if moved:
                self.build_props()
                self.status.set('Объект перемещён')

    def on_key(self, ev):
        if ev.key == 'escape':
            self.cancel_polygon()
        elif ev.key == 'enter' and self.mode == 'polygon':
            self.finish_polygon()
        elif ev.key == 'delete' and self.mode == 'select':
            self.delete_selected()

    # =========================================================== расчёт
    def _read_sim_params(self):
        return parse_sim_params(self.steps_var.get(), self.every_var.get())

    def update_sim_info(self):
        try:
            steps, every = self._read_sim_params()
        except ValueError:
            self.sim_info.set('Введите целые положительные числа.')
            return
        self.sim_info.set(sim_summary_text(sim_summary(self.scene, steps, every)))

    def run_simulation(self):
        if self.running:
            return
        try:
            steps, every = self._read_sim_params()
        except ValueError:
            messagebox.showerror('Ошибка', 'Число шагов и шаг сохранения — целые числа > 0')
            return
        self.cancel_polygon()
        self.sim_status.set('Подготовка сетки…')
        self.root.config(cursor='watch')
        self.root.update_idletasks()
        try:
            solver = FDTDSolver(self.scene)
        except SimulationError as e:
            messagebox.showerror('Невозможно начать расчёт', str(e))
            self.sim_status.set('')
            return
        finally:
            self.root.config(cursor='')
        warn = low_ppw_message(solver.points_per_wavelength())
        if warn and not messagebox.askyesno('Низкое разрешение', warn):
            self.sim_status.set('')
            return
        nfr = steps // every + 1
        warn = memory_message(nfr * solver.nx * solver.ny * 4)
        if warn and not messagebox.askyesno('Много памяти', warn):
            self.sim_status.set('')
            return
        try:
            frames = np.empty((nfr, solver.nx, solver.ny), np.float32)
        except MemoryError:
            messagebox.showerror('Ошибка', 'Недостаточно памяти для кадров')
            self.sim_status.set('')
            return
        frames[0] = solver.ez
        self.sim = dict(solver=solver, steps=steps, every=every, frames=frames, k=1,
                        frame_steps=[0], t0=time.perf_counter(),
                        scene=copy.deepcopy(self.scene))
        self.running = True
        self.run_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)
        self.progress.configure(maximum=steps, value=0)
        self.nb.select(self.tab_sim)
        self.root.after(1, self._sim_chunk)

    def stop_simulation(self):
        self.running = False

    def _sim_chunk(self):
        s = self.sim
        solver = s['solver']
        if not self.running:
            self._finish_simulation(stopped=True)
            return
        t_end = time.perf_counter() + 0.1
        while solver.n < s['steps'] and time.perf_counter() < t_end:
            solver.step()
            if solver.n % s['every'] == 0:
                s['frames'][s['k']] = solver.ez
                s['frame_steps'].append(solver.n)
                s['k'] += 1
        el = time.perf_counter() - s['t0']
        rate = solver.n / el if el > 0 else 0
        left = (s['steps'] - solver.n) / rate if rate > 0 else 0
        self.progress.configure(value=solver.n)
        self.sim_status.set(f'Шаг {solver.n} / {s["steps"]}   ({rate:.0f} шаг/с, '
                            f'осталось ≈ {left:.0f} с)')
        if solver.n >= s['steps']:
            self._finish_simulation(stopped=False)
        else:
            self.root.after(1, self._sim_chunk)

    def _finish_simulation(self, stopped):
        s = self.sim
        self.running = False
        self.run_btn.configure(state=tk.NORMAL)
        self.stop_btn.configure(state=tk.DISABLED)
        solver = s['solver']
        k = s['k']
        if k < 2:
            self.sim_status.set('Расчёт остановлен — нет сохранённых кадров.')
            return
        sc = s['scene']
        result = make_result(sc, solver, s['frames'][:k], s['frame_steps'][:k], s['every'])
        self.last_result = result
        self.sim = None
        self.reopen_btn.configure(state=tk.NORMAL)
        el = time.perf_counter() - s['t0']
        self.sim_status.set(f'{"Остановлено" if stopped else "Готово"}: {solver.n} шагов '
                            f'за {el:.1f} с, кадров: {k}.')
        PlayerWindow(self.root, result)

    def reopen_result(self):
        if self.last_result is not None:
            PlayerWindow(self.root, self.last_result)


def main():
    try:  # чёткий интерфейс на мониторах с масштабированием (Windows)
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass
    root = tk.Tk()
    EditorApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()

