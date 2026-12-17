"""Дымовой тест настольной версии: окно собирается, расчёт проходит до конца.

Нужен экран (на Windows и в обычной сессии это так). Без экрана тест пропускается.
"""
import os
import sys
import time
import tkinter as tk

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


@pytest.fixture(scope='module')
def root():
    try:
        r = tk.Tk()
    except tk.TclError:
        pytest.skip('нет графического окружения')
    yield r
    r.destroy()


@pytest.fixture
def app(root, monkeypatch):
    for w in root.winfo_children():
        w.destroy()
    from tkinter import messagebox
    monkeypatch.setattr(messagebox, 'showerror', lambda *a, **k: None)
    monkeypatch.setattr(messagebox, 'showinfo', lambda *a, **k: None)
    monkeypatch.setattr(messagebox, 'askyesno', lambda *a, **k: True)
    import main
    return main.EditorApp(root)


def test_window_builds_and_summary_updates(app):
    app.steps_var.set('200')
    app.every_var.set('10')
    app.update_sim_info()
    assert 'Будет сохранено кадров: 21' in app.sim_info.get()


def test_examples_load(app):
    app.load_example(1)
    kinds = [o.type for o in app.ed.scene.objects]
    assert 'white' in kinds and 'rect' in kinds


def test_add_and_edit_object(app):
    app.src_choice.set('Плоская волна')
    app.add_source()
    app.select(app.ed.scene.objects[-1])
    app.prop_vars['freq'][1].set('350')
    app.apply_props()
    assert app.ed.selected.params['freq'] == 350.0


def test_full_simulation_opens_player(app):
    app.steps_var.set('120')
    app.every_var.set('10')
    app.run_simulation()
    deadline = time.time() + 120
    while app.running and time.time() < deadline:
        app.root.update()
    for _ in range(5):
        app.root.update()
    assert app.last_result is not None
    assert app.last_result['frames'].shape[0] == 13
