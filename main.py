"""
2D FDTD-моделирование распространения света (TM-мода) с граничным условием PML.

Запуск:  python main.py
"""
import copy
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from draw import draw_scene  # noqa: E402
from editor import SceneEditor  # noqa: E402
from examples import EXAMPLES, make_example  # noqa: E402
from logic import (HELP_TEXT, fmt, guide_text, large_grid_message, low_ppw_message,  # noqa: E402
                   make_result, memory_message, object_info, parse_props, parse_scene_fields,
                   parse_sim_params, sim_summary, sim_summary_text)
from scene import (C, PARAM_SPECS, REGION_TYPES, SOURCE_TYPES, TYPE_NAMES, Scene,  # noqa: E402
                   format_points, param_help)
from solver import FDTDSolver, SimulationError  # noqa: E402
from player import PlayerWindow  # noqa: E402


class EditorApp:
    def __init__(self, root):
        self.root = root
        root.title('FDTD 2D (TM-мода, PML) — редактор сцены')
        root.geometry('1320x820')
        root.minsize(1000, 640)

        self.ed = SceneEditor()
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
        em = tk.Menu(fm, tearoff=False)
        for i, (name, _desc, _make) in enumerate(EXAMPLES):
            em.add_command(label=name, command=lambda i=i: self.load_example(i))
        fm.add_cascade(label='Примеры сцен', menu=em)
        fm.add_separator()
        fm.add_command(label='Открыть…', command=self.open_scene)
        fm.add_command(label='Сохранить…', command=self.save_scene)
        fm.add_separator()
        fm.add_command(label='Выход', command=self.root.destroy)
        m.add_cascade(label='Файл', menu=fm)
        hm = tk.Menu(m, tearoff=False)
        hm.add_command(label='Управление',
                       command=lambda: messagebox.showinfo('Справка', HELP_TEXT))
        hm.add_command(label='Пошаговая инструкция',
                       command=lambda: messagebox.showinfo('Пошаговая инструкция',
                                                           guide_text()))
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
        sc = self.ed.scene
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
        self.ed.apply_scene_values(v)
        self.load_scene_fields()
        self.redraw()
        self.update_sim_info()
        self.status.set('Параметры сцены применены')

    def set_scene(self, scene):
        self.cancel_polygon()
        self.ed.set_scene(scene)
        self.load_scene_fields()
        self.refresh_list()
        self.build_props()
        self.redraw()
        self.update_sim_info()

    def new_scene(self):
        sc = self.ed.scene
        self.set_scene(Scene(sc.width, sc.height, sc.resolution, sc.pml, sc.eps_bg))

    def load_example(self, index):
        scene, desc = make_example(index)
        self.set_scene(scene)
        self.status.set(desc)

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
            self.ed.scene.save(path)
            self.status.set(f'Сохранено: {path}')
        except OSError as e:
            messagebox.showerror('Ошибка', f'Не удалось сохранить файл:\n{e}')

    # ========================================================= объекты
    def _key_by_name(self, mapping, name):
        return next(k for k, v in mapping.items() if v == name)

    def add_source(self):
        otype = self._key_by_name(SOURCE_TYPES, self.src_choice.get())
        self.ed.add_source(otype)
        self.after_objects_changed()
        self.status.set(f'Добавлен источник: {TYPE_NAMES[otype]}')

    def add_region(self):
        otype = self._key_by_name(REGION_TYPES, self.reg_choice.get())
        if otype == 'polygon':
            self.ed.add_region(otype)
            self.status.set('Рисование многоугольника: щёлкайте по сцене. Двойной щелчок / '
                            'правая кнопка / Enter — замкнуть, Esc — отменить.')
            self.canvas.get_tk_widget().focus_set()
            return
        self.ed.add_region(otype)
        self.after_objects_changed()
        self.status.set(f'Добавлена область: {TYPE_NAMES[otype]}')

    def finish_polygon(self):
        try:
            self.ed.finish_polygon()
        except ValueError as e:
            self.status.set(str(e))
            return
        self.after_objects_changed()
        self.status.set('Многоугольник добавлен')

    def cancel_polygon(self):
        if self.ed.cancel_polygon():
            self.redraw()
            self.status.set('Рисование отменено')

    def after_objects_changed(self):
        self.refresh_list()
        self.build_props()
        self.redraw()
        self.update_sim_info()

    def refresh_list(self):
        objs = self.ed.scene.objects
        self.listbox.delete(0, tk.END)
        for i, o in enumerate(objs):
            self.listbox.insert(tk.END, f'{i + 1}. {o.label()}')
            self.listbox.itemconfigure(i, foreground='#b00' if o.is_source else '#004')
        if self.ed.selected in objs:
            i = objs.index(self.ed.selected)
            self.listbox.selection_set(i)
            self.listbox.see(i)

    def on_list_select(self, _ev=None):
        sel = self.listbox.curselection()
        self.ed.select(self.ed.scene.objects[sel[0]] if sel else None)
        self.build_props()
        self.redraw()

    def select(self, obj):
        self.ed.select(obj)
        self.listbox.selection_clear(0, tk.END)
        if obj is not None:
            i = self.ed.scene.objects.index(obj)
            self.listbox.selection_set(i)
            self.listbox.see(i)
            self.nb.select(self.tab_objects)
        self.build_props()
        self.redraw()

    def delete_selected(self):
        self.ed.delete_selected()
        self.after_objects_changed()

    def duplicate_selected(self):
        self.ed.duplicate_selected()
        self.after_objects_changed()

    def move_in_list(self, delta):
        self.ed.move_in_list(delta)
        self.after_objects_changed()

    # ------------------------------------------------------ свойства
    def build_props(self):
        for w in self.props_inner.winfo_children():
            w.destroy()
        self.prop_vars = {}
        obj = self.ed.selected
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
            hint = param_help(obj.type, key)
            ttk.Label(self.props_inner, text=label, wraplength=200).grid(
                row=r, column=0, sticky=tk.W, pady=1)
            if typ == 'bool':
                var = tk.BooleanVar(value=bool(obj.get(key)))
                widget = ttk.Checkbutton(self.props_inner, variable=var)
                widget.grid(row=r, column=1, sticky=tk.W)
            elif typ == 'points':
                var = tk.Text(self.props_inner, width=18, height=7, font=('Consolas', 9))
                var.insert('1.0', format_points(obj.params['points']))
                var.grid(row=r, column=1, sticky=tk.EW, pady=1)
                widget = var
            else:
                var = tk.StringVar(value=str(int(obj.get(key))) if typ == 'int'
                                   else fmt(obj.get(key)))
                widget = ttk.Entry(self.props_inner, textvariable=var, width=12)
                widget.grid(row=r, column=1, sticky=tk.EW, pady=1)
                widget.bind('<Return>', lambda ev: self.apply_props())
            widget.bind('<FocusIn>', lambda ev, h=hint: self.status.set(h))
            self.prop_vars[key] = (typ, var)
            r += 1
        self.props_inner.columnconfigure(1, weight=1)
        ttk.Button(self.props_inner, text='Применить', command=self.apply_props).grid(
            row=r, column=0, columnspan=2, sticky=tk.EW, pady=(8, 2))
        info = object_info(self.ed.scene, obj)
        if info:
            ttk.Label(self.props_inner, text=info, foreground='#444', wraplength=340,
                      justify=tk.LEFT).grid(row=r + 1, column=0, columnspan=2, sticky=tk.W)

    def apply_props(self):
        obj = self.ed.selected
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
        self.ed.apply_props(new, raw_x=raw.get('x', (None, None))[1],
                            raw_y=raw.get('y', (None, None))[1])
        self.after_objects_changed()
        self.status.set('Свойства объекта применены')

    # ========================================================= отрисовка
    def redraw(self):
        sc = self.ed.scene
        W, H = sc.width, sc.height
        view = None
        if self._view_for == (W, H):
            view = (self.ax.get_xlim(), self.ax.get_ylim())
        draw_scene(self.ax, sc, self.ed.selected, self.ed.poly_pts, self.ed.poly_cursor, view)
        self._view_for = (W, H)
        self.canvas.draw_idle()

    # ============================================================ мышь
    def _toolbar_busy(self):
        return bool(getattr(self.toolbar, 'mode', ''))

    def pick(self, x, y):
        tol = 0.012 * (self.ax.get_xlim()[1] - self.ax.get_xlim()[0])
        return self.ed.pick(x, y, tol)

    def on_press(self, ev):
        if self._toolbar_busy() or ev.inaxes is not self.ax or ev.xdata is None:
            return
        self.canvas.get_tk_widget().focus_set()
        x, y = ev.xdata, ev.ydata
        if self.ed.drawing:
            if ev.button == 3 or ev.dblclick:
                self.finish_polygon()
            elif ev.button == 1:
                self.ed.add_vertex(x, y)
                self.redraw()
            return
        if ev.button != 1:
            return
        obj = self.pick(x, y)
        if obj is not self.ed.selected:
            self.select(obj)
        if obj is not None:
            self.ed.begin_drag(obj, x, y)

    def on_motion(self, ev):
        if ev.inaxes is not self.ax or ev.xdata is None:
            return
        x, y = ev.xdata, ev.ydata
        if not self.ed.drawing and not self.ed.drag:
            self.status.set(f'x = {x:.3f} мкм,  y = {y:.3f} мкм')
        if self.ed.drag:
            self.ed.drag_to(x, y)
            self.redraw()
        elif self.ed.drawing and self.ed.poly_pts:
            self.ed.poly_cursor = (x, y)
            self.redraw()

    def on_release(self, _ev):
        if self.ed.end_drag():
            self.build_props()
            self.status.set('Объект перемещён')

    def on_key(self, ev):
        if ev.key == 'escape':
            self.cancel_polygon()
        elif ev.key == 'enter' and self.ed.drawing:
            self.finish_polygon()
        elif ev.key == 'delete' and not self.ed.drawing:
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
        self.sim_info.set(sim_summary_text(sim_summary(self.ed.scene, steps, every)))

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
            solver = FDTDSolver(self.ed.scene)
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
                        scene=copy.deepcopy(self.ed.scene))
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
        result = make_result(s['scene'], solver, s['frames'][:k], s['frame_steps'][:k],
                             s['every'])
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
