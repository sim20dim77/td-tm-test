"""Данные для просмотра рассчитанного поля. Общий код для настольной и веб-версии."""
import matplotlib
import numpy as np

MODES = ['Ez (поле)', '|Ez| (модуль)', 'Ez² (мгновенная интенсивность)',
         '⟨Ez²⟩ (усреднённая за период)']
CMAPS_SIGNED = ['RdBu_r', 'seismic', 'coolwarm', 'bwr', 'PuOr_r']
CMAPS_POS = ['inferno', 'magma', 'viridis', 'hot', 'gray']


def is_signed(mode):
    return mode == 0


def cmaps_for(mode):
    return CMAPS_SIGNED if is_signed(mode) else CMAPS_POS


def frame_data(frames, i, mode, avg_window):
    """Значения поля в кадре i для выбранного режима (массив (nx, ny))."""
    if mode == 0:
        return frames[i]
    if mode == 1:
        return np.abs(frames[i])
    if mode == 2:
        return frames[i] ** 2
    return np.mean(frames[max(0, i - avg_window + 1):i + 1].astype(np.float64) ** 2, axis=0)


def global_vmax(frames, mode, avg_window):
    """Общий масштаб цвета: 99.7-й перцентиль по выборке кадров."""
    nf = len(frames)
    ids = np.unique(np.linspace(nf // 4, nf - 1, 16).astype(int))
    vals = np.concatenate([np.abs(frame_data(frames, i, mode, avg_window)).ravel() for i in ids])
    v = float(np.percentile(vals, 99.7)) if vals.size else 1.0
    return v if v > 0 else 1e-12


def color_limits(mode, v):
    return (-v if is_signed(mode) else 0.0), v


def to_rgba(data, lo, hi, cmap_name):
    """Цвета для значений поля, uint8 (nx, ny, 4)."""
    t = np.clip((data - lo) / (hi - lo), 0.0, 1.0)
    return matplotlib.colormaps[cmap_name](t, bytes=True)
