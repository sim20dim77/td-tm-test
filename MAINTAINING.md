# Сопровождение проекта

Инструкция для того, кто знает Python, но не JavaScript. Все команды — для Windows PowerShell,
из папки проекта.

## 1. Карта файлов

| Что меняем | Где |
|---|---|
| Физика расчёта (PML, источники, материалы) | `solver.py`, `scene.py` (функции `_source_points`, `region_mask`) |
| Список параметров объектов и их подписи | `scene.py`, словарь `PARAM_SPECS` |
| Подсказки к параметрам | `scene.py`, словари `PARAM_HELP` и `PARAM_HELP_BY_TYPE` |
| Проверки ввода и тексты предупреждений | `logic.py` |
| Пошаговая инструкция и справка | `logic.py` (`GUIDE_STEPS`, `HELP_TEXT`) |
| Готовые примеры сцен | `examples.py` |
| Редактор (выбор, перетаскивание, многоугольники) | `editor.py` |
| Рисование сцены | `draw.py` |
| Интерфейс настольной версии | `main.py`, `player.py` |
| Интерфейс веб-версии | `web/web_app.py`, `web/index.html` |
| Список модулей, которые попадают в браузер | `build_web.py`, список `APP_SOURCES` |
| Эталонный расчёт для проверки | `tests/cases.py`, `tests/reference.json` |

## 2. Запуск

```powershell
pip install -r requirements.txt        # один раз
python main.py                         # настольная версия
```

Веб-версия:

```powershell
python build_web.py                    # собрать docs/ (первый раз скачает Pyodide, ~26 МБ)
python -m http.server 8000 --directory docs
```

Откройте `http://localhost:8000/`. Сервер нужно держать запущенным, пока пользуетесь сайтом.

## 3. Тесты

```powershell
pip install -r requirements-dev.txt    # один раз
python -m pytest tests
```

Что проверяют тесты:

* `test_logic.py`, `test_editor.py`, `test_examples.py` — логика без окна;
* `test_regression.py` — расчёт совпадает с `tests/reference.json`;
* `test_desktop_smoke.py` — настольное окно собирается и считает (нужен экран).

Если тест на эталон упал, сначала разберитесь, почему изменился расчёт. Файл `reference.json`
перезаписывать можно только после того, как вы осознанно изменили физику:

```powershell
python tests/cases.py
```

## 4. Публикация изменений

```powershell
python build_web.py                    # обязательно, если меняли .py-файлы
python -m pytest tests                 # проверка перед публикацией
git add -A
git commit -m "Краткое описание изменения"
git push
```

Команда `build_web.py` копирует модули в `docs/app/`. Без неё веб-версия останется старой.

## 5. Типовые правки

**Добавить параметр объекта.** Добавьте строку в `PARAM_SPECS` (`scene.py`) с ключом, подписью и типом
(`'float'`, `'int'`, `'bool'`, `'points'`). Добавьте текст подсказки в `PARAM_HELP`. Значение по
умолчанию задаётся в `Scene.default_params`. Интерфейсы строят поля по `PARAM_SPECS`, менять их
отдельно не нужно. `test_examples.py` упадёт, если подсказки не хватает.

**Добавить пример сцены.** Добавьте функцию и строку в список `EXAMPLES` в `examples.py`.
Обе версии подхватят пример автоматически.

**Обновить Pyodide.** Измените `PYODIDE_VERSION` в `build_web.py`, удалите папку `docs/pyodide/`,
выполните `python build_web.py`, затем запустите тесты и проверьте сайт вручную.

## 6. Если что-то сломалось

1. Запустите `python -m pytest tests` — тесты покажут, какой модуль ломается.
2. Веб-версия: откройте консоль браузера (F12, вкладка «Console»). Ошибки Python выводятся там же.
   В консоли доступен объект `window.pyodide`: например, `window.pyodide.runPython("import web_app")`.
3. Вернуться к рабочей версии можно через git: `git log` покажет коммиты, `git checkout <коммит> -- <файл>`
   вернёт нужный файл.

## 7. Чего не делать

* Не добавляйте в `web/index.html` внешние ссылки (CDN, шрифты): сайт должен работать без интернета
  и в сетях с ограничениями.
* Не меняйте формулы в `solver.py` без тестов и без пересчёта `reference.json`.
* Не редактируйте файлы в `docs/app/` и `docs/pyodide/` вручную: они перезаписываются `build_web.py`.
