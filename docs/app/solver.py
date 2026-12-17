"""
2D FDTD-решатель для TM-моды (Ez, Hx, Hy) с поглощающим слоем PML.

Схема — в нормированных полях (E~ = sqrt(eps0/mu0) E, D~ = D / sqrt(eps0 mu0)),
число Куранта c*dt/dx = 0.5. PML — формулировка Салливана
(D. M. Sullivan, «Electromagnetic Simulation Using the FDTD Method»):
поле Dz затухает с коэффициентами gi2, gi3 / gj2, gj3, поля H — с
коэффициентами fi1..fi3 / fj1..fj3 и интегральными членами ihx, ihy.

Источники «мягкие»: ток добавляется к Dz в каждой точке источника
(с билинейным распределением по 4 соседним узлам, что позволяет ставить
источник в произвольную точку и под любым углом).
"""
import math

import numpy as np

from scene import C, EPS_MIN, LINE_SOURCES


class SimulationError(Exception):
    pass


def _pml_profiles(n, npml):
    g2 = np.ones(n)
    g3 = np.ones(n)
    f1 = np.zeros(n)
    f2 = np.ones(n)
    f3 = np.ones(n)
    for i in range(npml):
        xnum = npml - i
        xn = 0.33 * (xnum / npml) ** 3
        g2[i] = g2[n - 1 - i] = 1 / (1 + xn)
        g3[i] = g3[n - 1 - i] = (1 - xn) / (1 + xn)
        xn = 0.33 * ((xnum - 0.5) / npml) ** 3
        f1[i] = f1[n - 2 - i] = xn
        f2[i] = f2[n - 2 - i] = 1 / (1 + xn)
        f3[i] = f3[n - 2 - i] = (1 - xn) / (1 + xn)
    return g2, g3, f1, f2, f3


class FDTDSolver:
    def __init__(self, scene):
        self.scene = scene
        self.nx, self.ny = nx, ny = scene.grid_shape()
        npml = int(scene.pml)
        if npml < 0 or 2 * npml + 6 > min(nx, ny):
            raise SimulationError('Слой PML слишком толстый для сцены такого размера')
        if not scene.sources:
            raise SimulationError('Добавьте на сцену хотя бы один источник')
        self.dx = scene.dx                # мкм
        self.dt = self.dx / (2 * C)       # пс
        if not math.isfinite(scene.eps_bg) or scene.eps_bg < EPS_MIN:
            raise SimulationError(f'ε фона должно быть не меньше {EPS_MIN}')
        target, disp_map = scene.rasterize_eps()
        self.index = np.sqrt(target)
        f32 = np.float32
        gi2, gi3, fi1, fi2, fi3 = _pml_profiles(nx, npml)
        gj2, gj3, fj1, fj2, fj3 = _pml_profiles(ny, npml)
        self.G3 = (gi3[1:, None] * gj3[None, 1:]).astype(f32)
        self.G2 = (0.5 * gi2[1:, None] * gj2[None, 1:]).astype(f32)
        self.hx_a = fj3[None, :-1].astype(f32)
        self.hx_b = fj2[None, :-1].astype(f32)
        self.hx_c = fi1[:, None].astype(f32)
        self.hy_a = fi3[:-1, None].astype(f32)
        self.hy_b = fi2[:-1, None].astype(f32)
        self.hy_c = fj1[None, :].astype(f32)

        self.dz = np.zeros((nx, ny), f32)
        self.ez = np.zeros((nx, ny), f32)
        self.hx = np.zeros((nx, ny), f32)
        self.hy = np.zeros((nx, ny), f32)
        self.ihx = np.zeros((nx, ny - 1), f32)
        self.ihy = np.zeros((nx - 1, ny), f32)
        self.n = 0

        self.blocks = []
        self.f_ref = None   # характерная (минимальная центральная) частота, ТГц
        self.f_max = 0.0
        self._build_sources()
        if not self.blocks:
            raise SimulationError('Все источники находятся за пределами расчётной области')
        self._build_materials(target, disp_map)
        self.ramp_time = 3.0 / self.f_ref  # плавное включение за 3 периода, пс

    def _build_materials(self, target, disp_map):
        n_max = max(float(self.index.real.max()), 1.0)
        f_nyquist = 0.25 / (n_max * self.dt)
        if not (0 < self.f_ref and self.f_max < f_nyquist):
            raise SimulationError(
                f'Частота источника ({self.f_max:g} ТГц) слишком высока для шага по времени '
                f'(предел Найквиста для n = {n_max:.2f}: {f_nyquist:.1f} ТГц).'
            )
        omega = 2 * math.tan(math.pi * self.f_ref * self.dt) / self.dt
        omega_max = 2 * math.tan(math.pi * self.f_max * self.dt) / self.dt

        drude = target.real < EPS_MIN
        lorentz = (~drude) & (disp_map > 1e-6) & (target.real > 1.0)

        # Базовая диэлектрическая проницаемость ε∞
        eps_inf = np.where(drude, 1.0, target.real).astype(np.float64)
        delta_eps = np.zeros_like(eps_inf)
        w0_sq = np.zeros_like(eps_inf)

        if np.any(lorentz):
            # Выбираем резонанс в УФ так, чтобы n(w) росло с частотой, но оставалось далеко от полюса
            ratio_sq = np.clip(disp_map, 0.0, 0.4)
            # Гарантируем, что резонанс w0 лежит минимум на 25% выше максимальной частоты источника
            w0 = np.maximum(omega / np.sqrt(np.maximum(ratio_sq, 1e-6)), 1.25 * omega_max)
            w0_sq = np.where(lorentz, w0 ** 2, 0.0)
            # Подбираем силу осциллятора delta_eps, чтобы на f_ref получить ровно target.real
            chi_ref = np.where(lorentz, target.real - 1.0, 0.0)
            scale = np.where(lorentz, (w0_sq - omega ** 2) / np.maximum(w0_sq, 1e-12), 1.0)
            # Часть восприимчивости (до 70%) отдаем резонансу Лоренца, остальное в ε∞ >= 1
            delta_eps = np.where(lorentz, np.minimum(0.7 * chi_ref * scale, chi_ref), 0.0)
            eps_inf = np.where(lorentz, target.real - delta_eps * (w0_sq / np.maximum(w0_sq - omega ** 2, 1e-12)),
                               eps_inf)

        self.eps = eps_inf
        sigma = np.where(drude, 0.0, omega * target.imag)
        self.has_lorentz = bool(np.any(lorentz))
        self.loss = bool(np.any(drude) or np.any(sigma) or self.has_lorentz)

        if not self.loss:
            self.gaz = (1 / self.eps).astype(np.float32)
            return

        # 1. Токи Друде (для металлов / плазмы с Re(eps) < 0.55)
        delta = np.where(drude, 1.0 - target.real, 1.0)
        gamma = np.where(drude, omega * target.imag / delta, 0.0)
        plasma_sq = np.where(drude, delta * (omega ** 2 + gamma ** 2), 0.0)
        half_dt = self.dt / 2
        damping = half_dt * gamma
        self.current_decay = ((1 - damping) / (1 + damping)).astype(np.float32)
        self.current_drive = (half_dt * plasma_sq / (1 + damping)).astype(np.float32)
        self.current = np.zeros_like(self.ez)
        self.current_weight = (half_dt * (1 + self.current_decay)).astype(np.float32)
        self.field_weight = (half_dt * (sigma + self.current_drive)).astype(np.float32)

        # 2. Осциллятор Лоренца (для дисперсионных диэлектриков)
        if self.has_lorentz:
            # Схема трапеций для dP/dt = V, dV/dt = w0^2 * (delta_eps * E - P)
            a_lor = (half_dt ** 2) * w0_sq
            denom = 1.0 + a_lor
            self.lor_c1 = ((1.0 - a_lor) / denom).astype(np.float32)
            self.lor_c2 = (self.dt / denom).astype(np.float32)
            self.lor_c3 = (a_lor * delta_eps / denom).astype(np.float32)
            self.lor_v1 = (-self.dt * w0_sq / denom).astype(np.float32)
            self.lor_v2 = (half_dt * w0_sq * delta_eps / denom).astype(np.float32)
            self.pol = np.zeros_like(self.ez)
            self.pol_v = np.zeros_like(self.ez)
            self.gaz = (1.0 / (self.eps + self.field_weight + self.lor_c3)).astype(np.float32)
        else:
            self.gaz = (1.0 / (self.eps + self.field_weight)).astype(np.float32)

    # ------------------------------------------------------------ источники
    def index_at(self, x, y):
        i = int(np.clip(round(x / self.dx), 0, self.nx - 1))
        j = int(np.clip(round(y / self.dx), 0, self.ny - 1))
        return float(self.index[i, j].real)

    def _build_sources(self):
        for obj in self.scene.sources:
            px, py, amp, phase, omega, fref = self._source_points(obj)
            if self._add_block(px, py, amp, phase, omega):
                self.f_ref = fref if self.f_ref is None else min(self.f_ref, fref)
                self.f_max = max(self.f_max, float(omega.max() / (2 * np.pi)))

    def _source_points(self, obj):
        """Точки источника: координаты (P,), амплитуды и фазы (P, K), частоты (K,)."""
        p = obj.params
        t = obj.type
        dx = self.dx
        x0, y0, A = p['x'], p['y'], p['amp']
        v = C / max(self.index_at(x0, y0), 1e-6)  # фазовая скорость в среде у источника
        if t == 'white':
            K = max(1, int(p['nfreq']))
            f = np.linspace(p['fmin'], p['fmax'], K) if K > 1 else \
                np.array([(p['fmin'] + p['fmax']) / 2])
        else:
            f = np.array([p['freq']], float)
        omega = 2 * np.pi * f         # рад/пс
        k = omega / v                 # рад/мкм
        K = len(f)
        a = math.radians(p.get('angle', 0.0))
        nvec = (math.cos(a), math.sin(a))
        tvec = (-math.sin(a), math.cos(a))

        if t in LINE_SOURCES:
            half = 2.5 * p['waist'] if t == 'beam' else p['length'] / 2
            m = max(1, int(math.ceil(2 * half / (dx / 2))))
            s = np.linspace(-half, half, m + 1)
            spacing = 2 * half / m
            px = x0 + s * tvec[0]
            py = y0 + s * tvec[1]
            w = np.full(s.shape, spacing / dx)
            phase = np.zeros((len(s), K))
            if t == 'beam':
                w *= np.exp(-(s / p['waist']) ** 2)
                F = p['focus']
                if F > 0:  # сферический фазовый фронт, сходящийся в фокус
                    phase = -k[None, :] * (np.sqrt(s ** 2 + F ** 2) - F)[:, None]
            amp = A * w[:, None] * np.ones((1, K))
            if t == 'white':
                rng = np.random.default_rng(int(p['seed']))
                shape = (1, K) if p['coherent'] else (len(s), K)
                phase = phase + rng.uniform(0, 2 * np.pi, shape)
                amp = amp * rng.rayleigh(1.0, shape) / math.sqrt(2 * K)
            # Однонаправленность: второй слой, сдвинутый на d назад, с противоположным
            # знаком и задержкой d/v гасит излучение в обратную сторону.
            d = max(dx, (v / f.max()) / 4)
            kd = k * d
            norm = np.maximum(2 * np.abs(np.sin(kd)), 0.3)
            amp = amp / norm[None, :]
            px = np.concatenate([px, px - d * nvec[0]])
            py = np.concatenate([py, py - d * nvec[1]])
            amp = np.concatenate([amp, -amp])
            phase = np.concatenate([phase, phase + kd[None, :]])
            return px, py, amp, phase, omega, float(f.mean())

        if t == 'point':
            r = p['radius']
            if r < dx / 2:
                px, py, w = np.array([x0]), np.array([y0]), np.array([1.0])
            else:
                h = dx / 2
                g = np.arange(-r, r + h / 2, h)
                GX, GY = np.meshgrid(g, g, indexing='ij')
                msk = GX ** 2 + GY ** 2 <= r * r
                px, py = x0 + GX[msk], y0 + GY[msk]
                w = np.full(px.shape, (h / dx) ** 2)
            amp = A * w[:, None] * np.ones((1, K))
            return px, py, amp, np.zeros_like(amp), omega, float(f[0])

        if t == 'dipole':
            # В TM-моде с полем Ez связан лишь магнитный диполь, лежащий в плоскости.
            # Он моделируется парой противофазных токов Jz, разнесённых поперёк момента:
            # диаграмма ~ |sin(φ)| относительно момента (нули вдоль оси момента).
            half = max(p['length'], dx) / 2
            px = np.array([x0 + half * tvec[0], x0 - half * tvec[0]])
            py = np.array([y0 + half * tvec[1], y0 - half * tvec[1]])
            norm = max(2 * abs(math.sin(k[0] * half)), 0.3)
            amp = (A / norm) * np.array([[1.0], [-1.0]])
            return px, py, amp, np.zeros_like(amp), omega, float(f[0])

        raise ValueError(t)

    def _add_block(self, px, py, amp, phase, omega):
        nx, ny = self.nx, self.ny
        gx = np.asarray(px) / self.dx
        gy = np.asarray(py) / self.dx
        keep = (gx >= 1) & (gx <= nx - 2) & (gy >= 1) & (gy <= ny - 2)
        if not keep.any():
            return False
        gx, gy = gx[keep], gy[keep]
        amp = np.ascontiguousarray(np.broadcast_to(amp, (len(keep), len(omega)))[keep])
        phase = np.ascontiguousarray(np.broadcast_to(phase, (len(keep), len(omega)))[keep])
        i0 = np.minimum(np.floor(gx).astype(np.int64), nx - 3)
        j0 = np.minimum(np.floor(gy).astype(np.int64), ny - 3)
        fx, fy = gx - i0, gy - j0
        idx = np.stack([i0 * ny + j0, (i0 + 1) * ny + j0,
                        i0 * ny + j0 + 1, (i0 + 1) * ny + j0 + 1], axis=1)
        w = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], axis=1)
        self.blocks.append(dict(idx=idx.ravel(), w=w.ravel(), amp=amp,
                                phase=phase, omega=np.asarray(omega, float)))
        return True

    def _inject(self, t):
        if t < self.ramp_time:
            ramp = 0.5 * (1 - math.cos(math.pi * t / self.ramp_time))
        else:
            ramp = 1.0
        dzf = self.dz.reshape(-1)
        for b in self.blocks:
            sig = (b['amp'] * np.sin(b['omega'][None, :] * t - b['phase'])).sum(axis=1)
            vals = (np.repeat(sig, 4) * b['w'] * ramp).astype(np.float32)
            np.add.at(dzf, b['idx'], vals)

    # ------------------------------------------------------------------ шаг
    def step(self, count=1):
        hx, hy, dz, ez = self.hx, self.hy, self.dz, self.ez
        for _ in range(count):
            t = self.n * self.dt
            dz[1:, 1:] *= self.G3
            dz[1:, 1:] += self.G2 * (hy[1:, 1:] - hy[:-1, 1:] - hx[1:, 1:] + hx[1:, :-1])
            self._inject(t)
            if self.loss:
                old_ez = ez.copy()
                rhs = dz - self.current_weight * self.current - self.field_weight * old_ez
                if self.has_lorentz:
                    pol_pred = self.lor_c1 * self.pol + self.lor_c2 * self.pol_v + self.lor_c3 * old_ez
                    rhs -= pol_pred
                np.multiply(self.gaz, rhs, out=ez)
            else:
                np.multiply(self.gaz, dz, out=ez)

            ez[0, :] = 0
            ez[-1, :] = 0
            ez[:, 0] = 0
            ez[:, -1] = 0

            if self.loss:
                self.current *= self.current_decay
                self.current += self.current_drive * (ez + old_ez)
                if self.has_lorentz:
                    e_sum = ez + old_ez
                    new_pol = self.lor_c1 * self.pol + self.lor_c2 * self.pol_v + self.lor_c3 * e_sum
                    new_v = self.lor_c1 * self.pol_v + self.lor_v1 * self.pol + self.lor_v2 * e_sum
                    self.pol[:] = new_pol
                    self.pol_v[:] = new_v
                    dz[:] = self.eps * ez + self.pol
                else:
                    np.multiply(self.eps, ez, out=dz)

            curl = ez[:, :-1] - ez[:, 1:]
            self.ihx += curl
            hx[:, :-1] = self.hx_a * hx[:, :-1] + self.hx_b * (0.5 * curl + self.hx_c * self.ihx)

            curl = ez[:-1, :] - ez[1:, :]
            self.ihy += curl
            hy[:-1, :] = self.hy_a * hy[:-1, :] - self.hy_b * (0.5 * curl + self.hy_c * self.ihy)
            self.n += 1

    def points_per_wavelength(self):
        """Минимальное число ячеек на длину волны (в самой плотной среде)."""
        lam = C / self.f_max / max(float(self.index.real.max()), 1e-6)
        return lam / self.dx


