"""Собирает веб-версию в папку docs/.

Запуск:  python build_web.py

Скачивает Pyodide и нужные научные пакеты в docs/pyodide/ (при повторном запуске
уже скачанные файлы не загружаются) и копирует Python-модули в docs/app/.
Готовый сайт не обращается к внешним серверам: всё лежит в docs/.
"""
import json
import os
import shutil
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(ROOT, 'docs')
APP_DIR = os.path.join(DOCS, 'app')
PYODIDE_DIR = os.path.join(DOCS, 'pyodide')

PYODIDE_VERSION = '314.0.8'
CDN = f'https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/'
CORE_FILES = ['pyodide.mjs', 'pyodide.asm.mjs', 'pyodide.asm.wasm', 'python_stdlib.zip',
              'pyodide-lock.json']
PACKAGES = ['numpy', 'matplotlib', 'pillow']

# Python-модули, которые загружаются в браузер (порядок не важен).
APP_SOURCES = [
    ('scene.py', 'scene.py'),
    ('solver.py', 'solver.py'),
    ('logic.py', 'logic.py'),
    ('editor.py', 'editor.py'),
    ('draw.py', 'draw.py'),
    ('playback.py', 'playback.py'),
    ('examples.py', 'examples.py'),
    ('web/web_app.py', 'web_app.py'),
    ('tests/cases.py', 'cases.py'),
]
DATA_SOURCES = [('tests/reference.json', 'reference.json')]


def download(name, url, dest):
    if os.path.exists(dest):
        return 0
    print('  скачиваю', name)
    tmp = dest + '.part'
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, 'wb') as f:
        shutil.copyfileobj(r, f)
    os.replace(tmp, dest)
    return os.path.getsize(dest)


def package_closure(lock, names):
    seen, stack = set(), list(names)
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        stack.extend(lock['packages'][name].get('depends', []))
    return sorted(seen)


def main():
    os.makedirs(PYODIDE_DIR, exist_ok=True)
    os.makedirs(APP_DIR, exist_ok=True)

    print('Pyodide', PYODIDE_VERSION)
    for name in CORE_FILES:
        download(name, CDN + name, os.path.join(PYODIDE_DIR, name))

    with open(os.path.join(PYODIDE_DIR, 'pyodide-lock.json'), encoding='utf-8') as f:
        lock = json.load(f)
    needed = package_closure(lock, PACKAGES)
    print('Пакеты (с зависимостями):', ', '.join(needed))
    for name in needed:
        file_name = lock['packages'][name]['file_name']
        download(file_name, CDN + file_name, os.path.join(PYODIDE_DIR, file_name))

    manifest = []
    for src, dst in APP_SOURCES:
        shutil.copyfile(os.path.join(ROOT, *src.split('/')), os.path.join(APP_DIR, dst))
        manifest.append(dst)
    for src, dst in DATA_SOURCES:
        shutil.copyfile(os.path.join(ROOT, *src.split('/')), os.path.join(APP_DIR, dst))
    with open(os.path.join(APP_DIR, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)

    shutil.copyfile(os.path.join(ROOT, 'web', 'index.html'), os.path.join(DOCS, 'index.html'))

    total = sum(os.path.getsize(os.path.join(d, f))
                for d in (PYODIDE_DIR, APP_DIR) for f in os.listdir(d))
    print(f'Готово: docs/ — {total / 2 ** 20:.1f} МБ')


if __name__ == '__main__':
    main()
