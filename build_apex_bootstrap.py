"""Build apex_bootstrap.py: the five runner cells as one plain Python file.

The notebook cells contain no IPython magics, so they run unchanged as a script.
This exists so the whole run fits in one Kaggle code cell:

    !curl -sL https://raw.githubusercontent.com/bothashaun-maker/apex-kaggle-ltx25-public/main/apex_bootstrap.py \\
         -o /kaggle/working/apex.py && python /kaggle/working/apex.py

The source of truth is the built notebook, so the two can never drift.
"""
import base64
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / 'apex_mv_runner.ipynb'
STAGES = ('setup', 'models', 'prep', 'start', 'harvest')

if not NOTEBOOK.exists():
    raise SystemExit('Build apex_mv_runner.ipynb first (build_apex_runner_nb.py).')

cells = {}
for cell in json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']:
    if cell.get('cell_type') == 'code' and cell.get('id') in STAGES:
        cells[cell['id']] = ''.join(cell['source'])
missing = [name for name in STAGES if name not in cells]
if missing:
    raise SystemExit(f'notebook is missing the cells: {missing}')

HEAD = '''#!/usr/bin/env python3
"""Apex LTX 2.5 music video on Kaggle - the whole run in one file.

    !curl -sL https://raw.githubusercontent.com/bothashaun-maker/apex-kaggle-ltx25-public/main/apex_bootstrap.py \\
         -o /kaggle/working/apex.py && python /kaggle/working/apex.py

It does, in order:
  1. installs ComfyUI v0.43.1 and the four node packs (Apex v2.6.6, KJNodes,
     PromptRelay, LTXVideo) with every dependency they need
  2. finds the pinned LTX 2.5 weights in /kaggle/input (any depth) and downloads
     whatever is missing
  3. writes the v24 music-video workflow, checks the media it expects
  4. starts ComfyUI, checks all 69 node types, opens a Cloudflare tunnel
  5. waits for the film and copies it to /kaggle/working/apex-mv/output/

Environment:
  APEX_RENDER_WAIT_MINUTES  how long step 5 waits (default 180)
  HF_TOKEN                 Hugging Face token; taken from the Kaggle secret of the
                           same name when it is not in the environment
"""
import os
import sys
import time
import base64

RENDER_WAIT_MINUTES = int(os.environ.get('APEX_RENDER_WAIT_MINUTES', '180'))
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
'''

FOOT = '''

# --- run the stages in order, in one namespace ---------------------------------
def banner(text):
    print('\\n' + '=' * 74, flush=True)
    print(text, flush=True)
    print('=' * 74, flush=True)

namespace = {'__name__': '__main__'}
for name in STAGES:
    banner(f'stage: {name}')
    started = time.time()
    exec(compile(STAGE_SOURCE[name], f'<{name}>', 'exec'), namespace)
    print(f'--- stage {name} finished in {time.time() - started:.1f}s', flush=True)
'''


def encode(source):
    return base64.b64encode(source.encode('utf-8')).decode()


parts = [HEAD]
parts.append('\n\nSTAGE_SOURCE = {\n')
for name in STAGES:
    parts.append(f"    '{name}': base64.b64decode('{encode(cells[name])}').decode('utf-8'),\n")
parts.append('}\n')
parts.append(FOOT)
text = ''.join(parts)

# The generated file must be valid Python and must contain nothing secret.
compile(text, 'apex_bootstrap.py', 'exec')
import re
for name, source in cells.items():
    if re.search(r'hf_[A-Za-z0-9]{30,}', source):
        raise SystemExit(f'refusing to publish: the {name} stage contains a Hugging Face token')

out = HERE / 'apex_bootstrap.py'
out.write_text(text, encoding='utf-8')
print(f'wrote {out} ({out.stat().st_size} bytes); stages: {", ".join(STAGES)}')
print('no token inside: True; parses: True')
