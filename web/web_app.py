"""Веб-версия FDTD 2D: интерфейс на Python, работает в браузере через Pyodide.

Весь интерфейс строится здесь, без самописного JavaScript. Расчёт, редактор и
рисование сцены общие с настольной версией: solver, scene, logic, editor, draw, playback.
"""
import asyncio
import base64
import copy
import io
import json
import math
import time

import numpy as np
from js import Blob, Object, URL, document, window
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image
from pyodide.ffi import create_once_callable, create_proxy, to_js

from draw import draw_scene
from editor import SceneEditor
from examples import EXAMPLES, make_example
from logic import (HELP_TEXT, fmt, guide_text, large_grid_message, low_ppw_message,
                   make_result, object_info, parse_props, parse_scene_fields, parse_sim_params,
                   sim_summary, sim_summary_text)
from playback import MODES, cmaps_for, color_limits, frame_data, global_vmax, to_rgba
from scene import (C, PARAM_SPECS, REGION_TYPES, SOURCE_TYPES, TYPE_NAMES, Scene,
                   format_points, param_help)
from solver import FDTDSolver, SimulationError

# Pyodide работает в памяти до ~2 ГБ, поэтому кадры в браузере ограничены мягче, чем в desktop.
BROWSER_MAX_FRAME_BYTES = 300 * 2 ** 20
CHUNK_SECONDS = 0.1           # сколько считаем подряд, прежде чем отдать управление браузеру
PLAYER_WIDTH = 600            # ширина изображения анимации, px
GIF_MAX_FRAMES = 150          # в браузере GIF короче, чем в desktop (300 кадров)
MODE_CURSORS = {'select': 'default', 'zoom_in': 'zoom-in', 'zoom_out': 'zoom-out', 'pan': 'move'}

KEEP = []   # ссылки на обработчики событий: без них сборщик мусора их удалит
APP = None


def el(tag, parent=None, text=None, cls=None, **attrs):
    e = document.createElement(tag)
    if text is not None:
        e.textContent = text
    if cls:
        e.className = cls
    for k, v in attrs.items():
        e.setAttribute(k.replace('_', '-'), str(v))
    if parent is not None:
        parent.appendChild(e)
    return e


def on(e, event, fn):
    proxy = create_proxy(fn)
    KEEP.append(proxy)
    e.addEventListener(event, proxy)
    return e


def button(parent, text, fn, cls='btn'):
    return on(el('button', parent, text=text, cls=cls), 'click', lambda ev: fn())


def on_enter(fn):
    def handler(ev):
        if ev.key == 'Enter':
            fn()
    return handler


def async_task(coro_fn):
    return lambda *args: asyncio.ensure_future(coro_fn())


def png_data_url(canvas):
    buf = io.BytesIO()
    canvas.print_png(buf)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def download_bytes(filename, data, mime):
    blob = Blob.new(to_js([to_js(memoryview(data))]),
                    to_js({'type': mime}, dict_converter=Object.fromEntries))
    link = el('a', document.body, download=filename)
    link.href = URL.createObjectURL(blob)
    link.click()
    link.remove()


def overlay_image(result, width, height):
    """Контуры объектов, PML и источники — прозрачным слоем того же размера, что кадр."""
    x0, x1, y0, y1 = result['extent']
    fig = Figure(figsize=(width / 100, height / 100), dpi=100, facecolor='none')
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], facecolor='none')
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axis('off')
    for o in result['outlines']:
        pts = np.vstack([o, o[:1]])
        ax.plot(pts[:, 0], pts[:, 1], color='k', lw=0.9, alpha=0.75)
    W, H = result['scene_size']
    p = result['pml_um']
    ax.add_patch(Rectangle((p, p), W - 2 * p, H - 2 * p, fill=False, ls='--', lw=0.8,
                           edgecolor='gray'))
    for x, y in result['sources']:
        ax.plot([x], [y], marker='*', color='lime', ms=9, mec='k', mew=0.5)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba()).copy())


class Player:
    """Просмотр анимации поля: тот же набор возможностей, что окно PlayerWindow в desktop."""

    def __init__(self, result, status):
        self.r = result
        self.frames = result['frames']
        self.nf = len(self.frames)
        self.status = status
        self.idx = 0
        self.playing = False
        self.task = None
        self.vmax_cache = {}
        self.last_cb = None
        x0, x1, y0, y1 = result['extent']
        self.dw = PLAYER_WIDTH
        self.dh = round(PLAYER_WIDTH * (y1 - y0) / (x1 - x0))
        self.overlay = overlay_image(result, self.dw, self.dh)

        self.root = el('div', document.body, cls='overlay')
        box = el('div', self.root, cls='player')
        head = el('div', box, cls='player-head')
        el('b', head, text='Анимация поля Ez — FDTD, TM-мода')
        button(head, '✕ Закрыть', self.close)
        row = el('div', box, cls='frame-row')
        self.img = el('img', row, alt='Кадр')
        self.img.style.width = f'{self.dw}px'
        self.cb_img = el('img', el('div', row, cls='cb'), alt='Шкала')
        self.cb_top = el('span', row.lastChild, text='')
        self.cb_bottom = el('span', row.lastChild, text='')
        el('div', box, text='x, мкм — горизонтальная ось; y, мкм — вертикальная', cls='caption')
        self.info = el('div', box, cls='hint')

        controls = el('div', box, cls='controls')
        button(controls, '⏮', lambda: self.show(0))
        button(controls, '◀', lambda: self.step(-1))
        self.play_btn = button(controls, '▶ Пуск', self.toggle_play)
        button(controls, '▶', lambda: self.step(1))
        button(controls, '⏭', lambda: self.show(self.nf - 1))
        self.scale = el('input', controls, type='range', min='0', max=str(self.nf - 1), value='0')
        on(self.scale, 'input', lambda ev: self.show(int(self.scale.value)))

        opts = el('div', box, cls='controls')
        el('span', opts, text='Кадров/с:')
        self.fps = el('input', opts, type='number', min='1', max='60', value='20', cls='num')
        el('span', opts, text='Показ:')
        self.mode = el('select', opts)
        for i, name in enumerate(MODES):
            el('option', self.mode, text=name).value = str(i)
        on(self.mode, 'change', lambda ev: self.on_mode())
        el('span', opts, text='Палитра:')
        self.cmap = el('select', opts)
        on(self.cmap, 'change', lambda ev: self.render())
        self.outlines = el('input', el('label', opts, text=' Контуры объектов'), type='checkbox')
        self.outlines.checked = True
        on(self.outlines, 'change', lambda ev: self.render())
        self.per_frame = el('input', el('label', opts, text=' Нормировать каждый кадр'),
                            type='checkbox')
        on(self.per_frame, 'change', lambda ev: self.render())
        self.loop = el('input', el('label', opts, text=' Зациклить'), type='checkbox')
        self.loop.checked = True
        button(opts, 'Сохранить GIF', async_task(self.save_gif))
        el('div', box, text='Пробел — пуск/пауза, ←/→ — по кадру', cls='caption')

        self.on_mode()

    # ------------------------------------------------------------- данные
    def mode_index(self):
        return int(self.mode.value)

    def fps_value(self):
        try:
            return max(1, min(60, int(self.fps.value)))
        except ValueError:
            return 20

    def global_vmax(self, mode):
        if mode not in self.vmax_cache:
            self.vmax_cache[mode] = global_vmax(self.frames, mode, self.r['avg_window'])
        return self.vmax_cache[mode]

    def compose(self, i):
        mode = self.mode_index()
        data = frame_data(self.frames, i, mode, self.r['avg_window'])
        if self.per_frame.checked:
            v = float(np.percentile(np.abs(data), 99.7)) or 1e-12
        else:
            v = self.global_vmax(mode)
        lo, hi = color_limits(mode, v)
        rgba = to_rgba(data, lo, hi, self.cmap.value)
        img = Image.fromarray(np.ascontiguousarray(rgba.transpose(1, 0, 2)[::-1]))
        img = img.resize((self.dw, self.dh), Image.BILINEAR).convert('RGBA')
        if self.outlines.checked:
            img = Image.alpha_composite(img, self.overlay)
        return img, lo, hi

    # ----------------------------------------------------------- вывод
    def on_mode(self):
        mode = self.mode_index()
        values = cmaps_for(mode)
        current = self.cmap.value if self.cmap.options.length else ''
        self.cmap.innerHTML = ''
        for name in values:
            el('option', self.cmap, text=name).value = name
        self.cmap.value = current if current in values else values[0]
        self.render()

    def render(self):
        img, lo, hi = self.compose(self.idx)
        buf = io.BytesIO()
        img.convert('RGB').save(buf, 'PNG')
        self.img.src = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
        key = (self.mode_index(), self.cmap.value, lo, hi)
        if key != self.last_cb:
            self.last_cb = key
            self.draw_colorbar(lo, hi)
        step = int(self.r['steps'][self.idx])
        t_fs = step * self.r['dt_fs']
        self.info.textContent = (f'Кадр {self.idx + 1} / {self.nf}   '
                                 f'(шаг {step}, t = {t_fs:.1f} фс)')

    def draw_colorbar(self, lo, hi):
        vals = np.repeat(np.linspace(hi, lo, 256)[:, None], 16, axis=1)
        strip = Image.fromarray(to_rgba(vals, lo, hi, self.cmap.value))
        buf = io.BytesIO()
        strip.convert('RGB').save(buf, 'PNG')
        self.cb_img.src = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
        self.cb_top.textContent = f'{hi:.3g}'
        self.cb_bottom.textContent = f'{lo:.3g}'

    def show(self, i):
        self.idx = int(np.clip(i, 0, self.nf - 1))
        self.scale.value = str(self.idx)
        self.render()

    def step(self, d):
        self.pause()
        self.show(self.idx + d)

    # ---------------------------------------------------- воспроизведение
    def toggle_play(self):
        if self.playing:
            self.pause()
            return
        if self.idx >= self.nf - 1:
            self.show(0)
        self.playing = True
        self.play_btn.textContent = '❚❚ Пауза'
        self.task = asyncio.ensure_future(self._play())

    def pause(self):
        self.playing = False
        self.play_btn.textContent = '▶ Пуск'

    async def _play(self):
        while self.playing:
            i = self.idx + 1
            if i >= self.nf:
                if not self.loop.checked:
                    self.pause()
                    break
                i = 0
            self.show(i)
            await asyncio.sleep(1 / self.fps_value())

    # ------------------------------------------------------------- GIF
    async def save_gif(self):
        self.pause()
        stride = max(1, math.ceil(self.nf / GIF_MAX_FRAMES))
        ids = list(range(0, self.nf, stride))
        out = []
        for n, i in enumerate(ids):
            img, _, _ = self.compose(i)
            out.append(img.convert('RGB').convert('P', palette=Image.Palette.ADAPTIVE))
            if n % 10 == 0:
                self.status(f'Готовлю GIF… {100 * n // len(ids)}%')
                await asyncio.sleep(0.01)
        buf = io.BytesIO()
        out[0].save(buf, format='GIF', save_all=True, append_images=out[1:],
                    duration=int(1000 / self.fps_value()), loop=0)
        download_bytes('animation.gif', buf.getvalue(), 'image/gif')
        self.status(f'GIF сохранён: {len(ids)} кадров')

    def close(self):
        self.pause()
        self.root.remove()


class WebApp:
    def __init__(self):
        self.ed = SceneEditor()
        self.mode = 'select'
        self.view = None
        self._view_for = None
        self.render_pending = False
        self.pan = None
        self.running = False
        self.sim = None
        self.last_result = None
        self.player = None
        self.prop_inputs = {}

        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasAgg(self.fig)

    # ---------------------------------------------------------- сборка
    def build(self):
        app = document.getElementById('app')
        header = el('header', app)
        el('h1', header, text='FDTD 2D (TM-мода, PML)')
        button(header, 'Новая сцена', self.new_scene, cls='btn')
        examples = el('select', header, cls='examples')
        el('option', examples, text='Примеры сцен…').value = ''
        for name, _desc, _make in EXAMPLES:
            el('option', examples, text=name).value = name
        on(examples, 'change', lambda ev: self.load_example(examples.selectedIndex - 1))
        button(header, 'Открыть JSON…', self.open_json)
        button(header, 'Сохранить JSON', self.save_json)
        button(header, 'Пошагово', lambda: window.alert(guide_text()))
        button(header, 'Справка', self.show_help)
        button(header, 'Проверка расчёта', async_task(self.selftest))

        self.file_input = el('input', app, type='file', accept='.json,application/json')
        self.file_input.hidden = True
        on(self.file_input, 'change', async_task(self.on_file_chosen))

        layout = el('div', app, cls='layout')
        left = el('section', layout, cls='canvas-col')
        tools = el('div', left, cls='tools')
        self.mode_btns = {}
        for key, label in [('select', 'Выбор и правка'), ('zoom_in', 'Лупа +'),
                           ('zoom_out', 'Лупа −'), ('pan', 'Сдвиг')]:
            b = button(tools, label, lambda k=key: self.set_mode(k))
            self.mode_btns[key] = b
        button(tools, 'Вид по умолчанию', self.reset_view)
        wrap = el('div', left, cls='scene-wrap')
        self.img = el('img', wrap, cls='scene-img', alt='Сцена')
        self.img.draggable = False
        on(self.img, 'mousedown', self.on_down)
        on(self.img, 'contextmenu', self.on_context)
        on(document, 'mousemove', self.on_move)
        on(document, 'mouseup', self.on_up)
        on(document, 'keydown', self.on_key)
        self.status_el = el('div', left, cls='status')
        self.set_mode('select')

        panel = el('aside', layout, cls='panel')
        tabs = el('div', panel, cls='tabs')
        self.tab_btns, self.tab_panels = {}, {}
        for name in ('Сцена', 'Объекты', 'Расчёт'):
            self.tab_btns[name] = button(tabs, name, lambda n=name: self.show_tab(n))
            self.tab_panels[name] = el('div', panel, cls='tab')
        self._build_scene_tab(self.tab_panels['Сцена'])
        self._build_objects_tab(self.tab_panels['Объекты'])
        self._build_sim_tab(self.tab_panels['Расчёт'])
        self.show_tab('Сцена')

    def _build_scene_tab(self, f):
        box = el('fieldset', f)
        el('legend', box, text='Параметры сцены')
        self.scene_inputs = {}
        rows = [('width', 'Ширина, мкм'), ('height', 'Высота, мкм'),
                ('resolution', 'Разрешение, ячеек/мкм'), ('pml', 'Толщина PML, ячеек'),
                ('eps_bg', 'ε фоновой среды')]
        for k, label in rows:
            row = el('div', box, cls='row')
            el('span', row, text=label)
            inp = el('input', row, type='text', cls='short')
            on(inp, 'keydown', on_enter(self.apply_scene))
            self.scene_inputs[k] = inp
        button(box, 'Применить', self.apply_scene)
        self.grid_info = el('div', box, cls='hint')

        src = el('fieldset', f)
        el('legend', src, text='Добавить источник излучения')
        self.src_select = el('select', src, cls='full')
        for label in SOURCE_TYPES.values():
            el('option', self.src_select, text=label)
        button(src, 'Добавить источник', self.add_source)

        reg = el('fieldset', f)
        el('legend', reg, text='Добавить область с оптической средой')
        self.reg_select = el('select', reg)
        for label in REGION_TYPES.values():
            el('option', self.reg_select, text=label)
        button(reg, 'Добавить область', self.add_region)
        el('div', reg, text='Многоугольник рисуется щелчками по сцене; двойной щелчок или '
                            'правая кнопка — замкнуть, Esc — отменить.', cls='hint')
        el('div', f, text='Новые объекты появляются в центре сцены — перетащите их мышью.',
           cls='hint')

    def _build_objects_tab(self, f):
        self.obj_list = el('select', f, size='9', cls='objlist')
        on(self.obj_list, 'change', self.on_list_change)
        bf = el('div', f, cls='btnrow')
        button(bf, 'Удалить', self.delete_selected)
        button(bf, 'Копия', self.duplicate_selected)
        button(bf, 'Выше', lambda: self.move_in_list(-1))
        button(bf, 'Ниже', lambda: self.move_in_list(1))
        box = el('fieldset', f)
        el('legend', box, text='Свойства выбранного объекта')
        self.props_box = el('div', box)

    def _build_sim_tab(self, f):
        box = el('fieldset', f)
        el('legend', box, text='Параметры расчёта')
        for label, value, attr in [('Число шагов по времени', '1200', 'steps'),
                                   ('Сохранять каждый N-й шаг', '4', 'every')]:
            row = el('div', box, cls='row')
            el('span', row, text=label)
            inp = el('input', row, type='text', cls='short', value=value)
            on(inp, 'input', lambda ev: self.update_sim_info())
            setattr(self, attr + '_inp', inp)
        self.sim_info = el('div', box, cls='hint')

        bf = el('div', f, cls='btnrow')
        self.run_btn = button(bf, '▶ Рассчитать', async_task(self.run_simulation))
        self.stop_btn = button(bf, '■ Остановить', self.stop_simulation)
        self.stop_btn.disabled = True
        self.progress = el('progress', f, value='0', max='1')
        self.sim_status = el('div', f, cls='hint')
        self.reopen_btn = button(f, 'Открыть последнюю анимацию', self.reopen_result)
        self.reopen_btn.disabled = True

    # ----------------------------------------------------------- вид
    def show_tab(self, name):
        for n, panel in self.tab_panels.items():
            panel.hidden = n != name
        for n, b in self.tab_btns.items():
            b.classList.toggle('on', n == name)

    def set_mode(self, key):
        self.mode = key
        for k, b in self.mode_btns.items():
            b.classList.toggle('on', k == key)
        self.img.style.cursor = MODE_CURSORS[key]

    def reset_view(self):
        self.view = None
        self.schedule_render()

    def set_status(self, text):
        self.status_el.textContent = text

    def schedule_render(self):
        if self.render_pending:
            return
        self.render_pending = True
        window.requestAnimationFrame(create_once_callable(lambda t: self.render_scene()))

    def render_scene(self):
        self.render_pending = False
        sc = self.ed.scene
        if self._view_for != (sc.width, sc.height):
            self.view = None
        self.view = draw_scene(self.ax, sc, self.ed.selected, self.ed.poly_pts,
                               self.ed.poly_cursor, self.view)
        self._view_for = (sc.width, sc.height)
        self.img.src = png_data_url(self.canvas)

    def to_data(self, ev):
        """Координаты курсора в единицах сцены: (x, y, внутри_ли_изображения)."""
        rect = self.img.getBoundingClientRect()
        if rect.width == 0:
            return None
        fw, fh = self.fig.bbox.width, self.fig.bbox.height
        px = (ev.clientX - rect.left) * fw / rect.width
        py = fh - (ev.clientY - rect.top) * fh / rect.height
        x, y = self.ax.transData.inverted().transform((px, py))
        inside = 0 <= px <= fw and 0 <= py <= fh
        return float(x), float(y), inside

    def tol(self):
        x0, x1 = self.ax.get_xlim()
        return 0.012 * (x1 - x0)

    # --------------------------------------------------------- мышь
    def on_down(self, ev):
        if ev.button != 0:
            return
        p = self.to_data(ev)
        if p is None or not p[2]:
            return
        x, y, _ = p
        if self.ed.drawing:
            if ev.detail >= 2:
                self.finish_polygon()
            else:
                self.ed.add_vertex(x, y)
                self.schedule_render()
            return
        if self.mode == 'select':
            obj = self.ed.pick(x, y, self.tol())
            if obj is not self.ed.selected:
                self.select(obj)
            if obj is not None:
                self.ed.begin_drag(obj, x, y)
        elif self.mode in ('zoom_in', 'zoom_out'):
            self.zoom_at(x, y, 0.5 if self.mode == 'zoom_in' else 2.0)
        elif self.mode == 'pan':
            self.pan = (x, y, self.view)

    def on_context(self, ev):
        if self.ed.drawing:
            ev.preventDefault()
            self.finish_polygon()

    def on_move(self, ev):
        p = self.to_data(ev)
        if p is None:
            return
        x, y, inside = p
        if self.pan is not None:
            x0, y0, (xl, yl) = self.pan
            dx, dy = x - x0, y - y0
            self.view = ((xl[0] - dx, xl[1] - dx), (yl[0] - dy, yl[1] - dy))
            self.schedule_render()
            return
        if self.ed.drag:
            self.ed.drag_to(x, y)
            self.schedule_render()
            return
        if self.ed.drawing:
            if self.ed.poly_pts and inside:
                self.ed.poly_cursor = (x, y)
                self.schedule_render()
            return
        if inside:
            self.set_status(f'x = {x:.3f} мкм,  y = {y:.3f} мкм')

    def on_up(self, ev):
        self.pan = None
        if self.ed.end_drag():
            self.build_props()
            self.set_status('Объект перемещён')

    def zoom_at(self, x, y, factor):
        (x0, x1), (y0, y1) = self.view
        self.view = ((x - (x - x0) * factor, x + (x1 - x) * factor),
                     (y - (y - y0) * factor, y + (y1 - y) * factor))
        self.schedule_render()

    def on_key(self, ev):
        if document.activeElement.tagName in ('INPUT', 'TEXTAREA', 'SELECT'):
            return
        if self.player is not None and self.player.root.isConnected:
            self.player_key(ev)
            return
        if ev.key == 'Escape':
            self.cancel_polygon()
        elif ev.key == 'Enter' and self.ed.drawing:
            self.finish_polygon()
        elif ev.key == 'Delete' and not self.ed.drawing:
            self.delete_selected()

    def player_key(self, ev):
        p = self.player
        if ev.key == ' ':
            p.pause() if p.playing else p.toggle_play()
        elif ev.key == 'ArrowLeft':
            p.step(-1)
        elif ev.key == 'ArrowRight':
            p.step(1)
        elif ev.key == 'Home':
            p.show(0)
        elif ev.key == 'End':
            p.show(p.nf - 1)
        else:
            return
        ev.preventDefault()

    # ------------------------------------------------------ сцена
    def load_scene_fields(self):
        sc = self.ed.scene
        for k in ('width', 'height', 'resolution', 'pml', 'eps_bg'):
            self.scene_inputs[k].value = fmt(getattr(sc, k))
        nx, ny = sc.grid_shape()
        self.grid_info.textContent = (f'Сетка: {nx} × {ny} узлов, dx = {sc.dx * 1000:.4g} нм, '
                                      f'dt = {sc.dx / (2 * C) * 1000:.4g} фс.\n'
                                      f'PML: {sc.pml_um:.3g} мкм с каждой стороны.')

    def apply_scene(self):
        try:
            v = parse_scene_fields({k: inp.value for k, inp in self.scene_inputs.items()})
            nx = round(v['width'] * v['resolution']) + 1
            ny = round(v['height'] * v['resolution']) + 1
            warn = large_grid_message(nx, ny)
            if warn and not window.confirm(warn):
                return
        except ValueError as e:
            window.alert(str(e))
            return
        self.ed.apply_scene_values(v)
        self.load_scene_fields()
        self.schedule_render()
        self.update_sim_info()
        self.set_status('Параметры сцены применены')

    def set_scene(self, scene):
        self.cancel_polygon()
        self.ed.set_scene(scene)
        self.load_scene_fields()
        self.refresh_list()
        self.build_props()
        self.schedule_render()
        self.update_sim_info()

    def new_scene(self):
        sc = self.ed.scene
        self.set_scene(Scene(sc.width, sc.height, sc.resolution, sc.pml, sc.eps_bg))
        self.set_status('Новая сцена')

    def load_example(self, index):
        if index < 0:
            return
        scene, desc = make_example(index)
        self.set_scene(scene)
        self.set_status(desc)

    def save_json(self):
        text = json.dumps(self.ed.scene.to_dict(), ensure_ascii=False, indent=2)
        download_bytes('scene.json', text.encode('utf-8'), 'application/json')
        self.set_status('Сцена сохранена в файл scene.json')

    def open_json(self):
        self.file_input.click()

    async def on_file_chosen(self):
        chosen = self.file_input.files.item(0)
        if chosen is None:
            return
        text = await chosen.text()
        self.file_input.value = ''
        try:
            scene = Scene.from_dict(json.loads(text))
        except Exception as e:  # noqa: BLE001
            window.alert(f'Не удалось открыть файл:\n{e}')
            return
        self.set_scene(scene)
        self.set_status(f'Загружено: {chosen.name}')

    def show_help(self):
        window.alert(HELP_TEXT + '\n\nВеб-версия: кнопки «Лупа +», «Лупа −», «Сдвиг» над сценой '
                                 'управляют видом; Delete — удалить выбранный объект.')

    # ------------------------------------------------------ объекты
    def add_source(self):
        otype = list(SOURCE_TYPES)[self.src_select.selectedIndex]
        self.ed.add_source(otype)
        self.after_objects_changed()
        self.set_status(f'Добавлен источник: {TYPE_NAMES[otype]}')

    def add_region(self):
        otype = list(REGION_TYPES)[self.reg_select.selectedIndex]
        self.ed.add_region(otype)
        if otype == 'polygon':
            self.set_status('Рисование многоугольника: щёлкайте по сцене. Двойной щелчок / '
                            'правая кнопка / Enter — замкнуть, Esc — отменить.')
            self.schedule_render()
            return
        self.after_objects_changed()
        self.set_status(f'Добавлена область: {TYPE_NAMES[otype]}')

    def finish_polygon(self):
        try:
            self.ed.finish_polygon()
        except ValueError as e:
            self.set_status(str(e))
            return
        self.after_objects_changed()
        self.set_status('Многоугольник добавлен')

    def cancel_polygon(self):
        if self.ed.cancel_polygon():
            self.schedule_render()
            self.set_status('Рисование отменено')

    def select(self, obj):
        self.ed.select(obj)
        self.refresh_list()
        if obj is not None:
            self.show_tab('Объекты')
        self.build_props()
        self.schedule_render()

    def after_objects_changed(self):
        self.refresh_list()
        self.build_props()
        self.schedule_render()
        self.update_sim_info()

    def refresh_list(self):
        objs = self.ed.scene.objects
        self.obj_list.innerHTML = ''
        for i, o in enumerate(objs):
            opt = el('option', self.obj_list, text=f'{i + 1}. {o.label()}')
            opt.value = str(i)
            opt.style.color = '#b00' if o.is_source else '#004'
        if self.ed.selected in objs:
            self.obj_list.selectedIndex = objs.index(self.ed.selected)

    def on_list_change(self, ev):
        idx = self.obj_list.selectedIndex
        objs = self.ed.scene.objects
        self.ed.select(objs[idx] if 0 <= idx < len(objs) else None)
        self.build_props()
        self.schedule_render()

    def delete_selected(self):
        self.ed.delete_selected()
        self.after_objects_changed()

    def duplicate_selected(self):
        self.ed.duplicate_selected()
        self.after_objects_changed()

    def move_in_list(self, delta):
        self.ed.move_in_list(delta)
        self.after_objects_changed()

    def build_props(self):
        box = self.props_box
        box.innerHTML = ''
        self.prop_inputs = {}
        obj = self.ed.selected
        if obj is None:
            el('div', box, text='Объект не выбран. Щёлкните по объекту на сцене или в списке.',
               cls='hint')
            return
        el('div', box, text=TYPE_NAMES[obj.type], cls='prop-title')
        grid = el('div', box, cls='grid2')
        self.prop_hint = el('div', box, cls='hint')
        for key, label, typ in PARAM_SPECS[obj.type]:
            hint = param_help(obj.type, key)
            el('span', grid, text=label, title=hint)
            if typ == 'bool':
                inp = el('input', grid, type='checkbox')
                inp.checked = bool(obj.get(key))
            elif typ == 'points':
                inp = el('textarea', grid, rows='6')
                inp.value = format_points(obj.params['points'])
            else:
                inp = el('input', grid, type='text')
                inp.value = str(int(obj.get(key))) if typ == 'int' else fmt(obj.get(key))
                on(inp, 'keydown', on_enter(self.apply_props))
            on(inp, 'focus', lambda ev, h=hint: self.show_prop_hint(h))
            self.prop_inputs[key] = (typ, inp)
        button(box, 'Применить', self.apply_props)
        info = object_info(self.ed.scene, obj)
        if info:
            el('div', box, text=info, cls='hint')

    def show_prop_hint(self, text):
        self.prop_hint.textContent = text

    def apply_props(self):
        obj = self.ed.selected
        if obj is None:
            return
        raw = {}
        for key, (typ, inp) in self.prop_inputs.items():
            raw[key] = (typ, inp.checked if typ == 'bool' else inp.value)
        try:
            new = parse_props(obj.type, raw)
        except ValueError as e:
            window.alert(str(e))
            return
        self.ed.apply_props(new, raw_x=raw.get('x', (None, None))[1],
                            raw_y=raw.get('y', (None, None))[1])
        self.after_objects_changed()
        self.set_status('Свойства объекта применены')

    # ------------------------------------------------------ расчёт
    def sim_params(self):
        return parse_sim_params(self.steps_inp.value, self.every_inp.value)

    def update_sim_info(self):
        try:
            steps, every = self.sim_params()
        except ValueError:
            self.sim_info.textContent = 'Введите целые положительные числа.'
            return
        self.sim_info.textContent = sim_summary_text(sim_summary(self.ed.scene, steps, every))

    async def run_simulation(self):
        if self.running:
            return
        try:
            steps, every = self.sim_params()
        except ValueError:
            window.alert('Число шагов и шаг сохранения — целые числа > 0')
            return
        self.cancel_polygon()
        self.sim_status.textContent = 'Подготовка сетки…'
        await asyncio.sleep(0.01)
        try:
            solver = FDTDSolver(self.ed.scene)
        except SimulationError as e:
            window.alert(str(e))
            self.sim_status.textContent = ''
            return
        warn = low_ppw_message(solver.points_per_wavelength())
        if warn and not window.confirm(warn):
            self.sim_status.textContent = ''
            return
        nfr = steps // every + 1
        frame_bytes = nfr * solver.nx * solver.ny * 4
        if frame_bytes > BROWSER_MAX_FRAME_BYTES:
            window.alert(f'Кадры займут ≈ {frame_bytes / 2 ** 20:.0f} МБ — для браузера это '
                         f'слишком много (лимит {BROWSER_MAX_FRAME_BYTES // 2 ** 20} МБ). '
                         f'Увеличьте шаг сохранения или уменьшите разрешение.')
            self.sim_status.textContent = ''
            return
        frames = np.empty((nfr, solver.nx, solver.ny), np.float32)
        frames[0] = solver.ez
        self.sim = dict(solver=solver, steps=steps, every=every, frames=frames, k=1,
                        frame_steps=[0], t0=time.perf_counter(),
                        scene=copy.deepcopy(self.ed.scene))
        self.running = True
        self.run_btn.disabled = True
        self.stop_btn.disabled = False
        self.progress.max = str(steps)
        self.progress.value = '0'
        self.show_tab('Расчёт')
        await self._sim_loop()

    async def _sim_loop(self):
        s = self.sim
        solver = s['solver']
        while self.running and solver.n < s['steps']:
            t_end = time.perf_counter() + CHUNK_SECONDS
            while solver.n < s['steps'] and time.perf_counter() < t_end:
                solver.step()
                if solver.n % s['every'] == 0:
                    s['frames'][s['k']] = solver.ez
                    s['frame_steps'].append(solver.n)
                    s['k'] += 1
            el_s = time.perf_counter() - s['t0']
            rate = solver.n / el_s if el_s > 0 else 0
            left = (s['steps'] - solver.n) / rate if rate > 0 else 0
            self.progress.value = str(solver.n)
            self.sim_status.textContent = (f'Шаг {solver.n} / {s["steps"]}   '
                                           f'({rate:.0f} шаг/с, осталось ≈ {left:.0f} с)')
            await asyncio.sleep(0.01)
        self._finish_simulation(stopped=solver.n < s['steps'])

    def stop_simulation(self):
        self.running = False

    def _finish_simulation(self, stopped):
        s = self.sim
        self.running = False
        self.run_btn.disabled = False
        self.stop_btn.disabled = True
        solver = s['solver']
        k = s['k']
        self.sim = None
        if k < 2:
            self.sim_status.textContent = 'Расчёт остановлен — нет сохранённых кадров.'
            return
        self.last_result = make_result(s['scene'], solver, s['frames'][:k],
                                       s['frame_steps'][:k], s['every'])
        self.reopen_btn.disabled = False
        el_s = time.perf_counter() - s['t0']
        self.sim_status.textContent = (f'{"Остановлено" if stopped else "Готово"}: '
                                       f'{solver.n} шагов за {el_s:.1f} с, кадров: {k}.')
        self.open_player(self.last_result)

    def open_player(self, result):
        if self.player is not None:
            self.player.close()
        self.player = Player(result, self.set_status)

    def reopen_result(self):
        if self.last_result is not None:
            self.open_player(self.last_result)

    # ------------------------------------------------------ проверка
    async def selftest(self):
        import cases
        with open('reference.json', encoding='utf-8') as f:
            ref = json.load(f)
        worst = 0.0
        for name in cases.CASES:
            self.set_status(f'Проверка расчёта: {name}…')
            await asyncio.sleep(0.01)
            got = cases.run_case(name)
            for key in ('sum_ez', 'sum_abs_ez', 'max_abs_ez'):
                worst = max(worst, abs(got[key] - ref[name][key]) / max(abs(ref[name][key]), 1e-12))
            e_ref = np.array(ref[name]['energy'])
            e_got = np.array(got['energy'])
            worst = max(worst, float(np.max(np.abs(e_got - e_ref) / np.maximum(np.abs(e_ref), 1e-12))))
        self.set_status('')
        verdict = 'совпадает' if worst < 1e-4 else 'ОТЛИЧАЕТСЯ'
        window.alert(f'Проверка расчёта: результат {verdict} с эталоном.\n'
                     f'Наибольшее относительное отличие: {worst:.2e} (допуск 1e-4).')


async def start():
    global APP
    APP = WebApp()
    APP.build()
    APP.load_scene_fields()
    APP.refresh_list()
    APP.build_props()
    APP.render_scene()
    APP.update_sim_info()
    APP.set_status('Готово. Щёлкните по объекту, чтобы выбрать его.')
    document.getElementById('app').hidden = False
