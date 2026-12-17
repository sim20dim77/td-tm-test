"""Редактор сцены без интерфейса: выбор, добавление, перетаскивание, многоугольники.

Общий код для настольной (tkinter) и веб-версии.
"""
import copy

from logic import apply_params
from scene import SceneObject, example_scene, hit_test


class SceneEditor:
    def __init__(self, scene=None):
        self.scene = scene if scene is not None else example_scene()
        self.selected = None
        self.drawing = False   # рисуется многоугольник
        self.poly_pts = []
        self.poly_cursor = None
        self.drag = None

    # ------------------------------------------------------------ сцена
    def set_scene(self, scene):
        self.cancel_polygon()
        self.scene = scene
        self.selected = None

    def apply_scene_values(self, v):
        sc = self.scene
        sc.width, sc.height, sc.resolution = v['width'], v['height'], v['resolution']
        sc.pml, sc.eps_bg = int(v['pml']), v['eps_bg']

    # ---------------------------------------------------------- объекты
    def select(self, obj):
        self.selected = obj

    def _after_change(self, select=None):
        if select is not None:
            self.selected = select
        if self.selected not in self.scene.objects:
            self.selected = None

    def add_source(self, otype):
        obj = SceneObject(otype, self.scene.default_params(otype))
        self.scene.objects.append(obj)
        self._after_change(select=obj)
        return obj

    def add_region(self, otype):
        """Добавляет область. Для многоугольника включает рисование и возвращает None."""
        if otype == 'polygon':
            self.drawing = True
            self.poly_pts = []
            self.poly_cursor = None
            return None
        obj = SceneObject(otype, self.scene.default_params(otype))
        self.insert_region(obj)
        return obj

    def insert_region(self, obj):
        # области вставляются перед источниками, чтобы список был упорядоченным
        objs = self.scene.objects
        pos = next((i for i, o in enumerate(objs) if o.is_source), len(objs))
        objs.insert(pos, obj)
        self._after_change(select=obj)

    def add_vertex(self, x, y):
        self.poly_pts.append((x, y))

    def finish_polygon(self):
        """Замыкает многоугольник. Бросает ValueError, если вершин меньше трёх."""
        if len(self.poly_pts) < 3:
            raise ValueError('Нужно минимум 3 вершины')
        obj = SceneObject('polygon', dict(n=1.5, kappa=0.0, points=[list(p) for p in self.poly_pts],
                                          disp=0.0))
        self.drawing = False
        self.poly_pts = []
        self.poly_cursor = None
        self.insert_region(obj)
        return obj

    def cancel_polygon(self):
        """Отменяет рисование. Возвращает True, если рисование шло."""
        if not self.drawing:
            return False
        self.drawing = False
        self.poly_pts = []
        self.poly_cursor = None
        return True

    def delete_selected(self):
        if self.selected is None:
            return
        self.scene.objects.remove(self.selected)
        self.selected = None
        self._after_change()

    def duplicate_selected(self):
        if self.selected is None:
            return None
        obj = self.selected.copy()
        d = 0.05 * min(self.scene.width, self.scene.height)
        obj.move(d, -d)
        objs = self.scene.objects
        objs.insert(objs.index(self.selected) + 1, obj)
        self._after_change(select=obj)
        return obj

    def move_in_list(self, delta):
        if self.selected is None:
            return
        objs = self.scene.objects
        i = objs.index(self.selected)
        j = i + delta
        if 0 <= j < len(objs):
            objs[i], objs[j] = objs[j], objs[i]
            self._after_change()

    def apply_props(self, new, raw_x=None, raw_y=None):
        """Применяет параметры (результат logic.parse_props) к выбранному объекту."""
        if self.selected is None:
            return
        apply_params(self.selected, new, raw_x, raw_y)
        self._after_change()

    # ------------------------------------------------------------ мышь
    def pick(self, x, y, tol):
        for obj in reversed(self.scene.sources):
            if hit_test(obj, x, y, tol):
                return obj
        for obj in reversed(self.scene.regions):
            if hit_test(obj, x, y, tol):
                return obj
        return None

    def begin_drag(self, obj, x, y):
        self.drag = dict(obj=obj, x0=x, y0=y, orig=copy.deepcopy(obj.params), moved=False)

    def drag_to(self, x, y):
        d = self.drag
        d['obj'].params = copy.deepcopy(d['orig'])
        d['obj'].move(x - d['x0'], y - d['y0'])
        d['moved'] = True

    def end_drag(self):
        """Завершает перетаскивание. Возвращает True, если объект сдвинулся."""
        if not self.drag:
            return False
        moved = self.drag['moved']
        self.drag = None
        return moved
