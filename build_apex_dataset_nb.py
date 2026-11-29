"""Build research/apex_mv_dataset.ipynb from the kit in research/apex_kit/.

The notebook mirrors the JJP H3 camera notebook that already works: an embedded
runtime zip, credentials resolved in the parent cell, a live access check before
anything large is downloaded, then the kit selects scratch, streams one file at a
time into a Kaggle Dataset and writes a receipt.

Run:  python build_apex_dataset_nb.py
"""
import base64
import io
import json
import os
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
KIT = HERE / 'apex_kit'
NB = HERE / 'apex_mv_dataset.ipynb'

# The Hugging Face token is baked into the notebook: LTX-2.5 is a gated repository.
# Pass it in the environment so the generator itself never stores it:
#   APEX_HF_TOKEN=hf_... python build_apex_dataset_nb.py
# APEX_TOKEN_MODE=secrets leaves the token out of the notebook; it is then read from the
# Kaggle secret named HF_TOKEN at run time, so the notebook can be published.
TOKEN_MODE = os.environ.get('APEX_TOKEN_MODE', 'embed')
HF_TOKEN = os.environ.get('APEX_HF_TOKEN', '')
if not HF_TOKEN and TOKEN_MODE == 'embed':
    raise SystemExit('Set APEX_HF_TOKEN to the Hugging Face token that has access to Lightricks/LTX-2.5.')
if TOKEN_MODE == 'secrets':
    HF_TOKEN = ''

MODULES = ['apex_common.py', 'apex_dataset.py', 'apex_check_dataset.py', 'apex_assets.json']
blob = io.BytesIO()
with zipfile.ZipFile(blob, 'w', zipfile.ZIP_DEFLATED) as archive:
    for name in MODULES:
        archive.write(KIT / name, name)
B64 = base64.b64encode(blob.getvalue()).decode()

catalog = json.loads((KIT / 'apex_assets.json').read_text(encoding='utf-8'))
TOTAL = sum(a['bytes'] for a in catalog['assets'])
GIB = 1024 ** 3

ROWS = '\n'.join(
    f"| `{a['name']}` | {a['bytes']:,} | {a['bytes']/GIB:.2f} GiB | `{a['sha256'][:16]}…` | `{a['repo']}` |"
    for a in catalog['assets'])

MD = f"""# Apex MV LTX 2.5 models: ONE Kaggle Dataset

**CPU only: Accelerator None, Internet ON. No manual Save Version or PC upload.**

This builds one complete Dataset: the {len(catalog['assets'])} pinned model files the
music-video graph needs, **{TOTAL:,} bytes ({TOTAL/GIB:.2f} GiB)**.

| file | bytes | size | sha256 | repository |
| --- | --- | --- | --- | --- |
{ROWS}

Five files come from `{catalog['repo']}` at commit `{catalog['revision']}` (gated). The
sixth, `qwen3vl_4b_fp8_scaled.safetensors`, comes from `Comfy-Org/Qwen3-VL` at commit
`{catalog['sources'][1]['revision']}` and is **public** (Apache-2.0, no access request).

## Secrets

- `KAGGLE_KEY` + `KAGGLE_USERNAME` — the Kaggle upload. These are the two secrets this
  account already has; kaggle 2.2.5 authenticates with them through the legacy key path.
- The Hugging Face token is read from a Kaggle secret named `HF_TOKEN`
  (Add-ons -> Secrets -> Add New). `{catalog['repo']}` is a **gated** repository: every
  request without an accepted licence and a token answers `401 Access to model
  {catalog['repo']} is restricted`. The token belongs to the account that accepted the
  repository licence. Nothing is downloaded when access is refused. The
  `Comfy-Org/Qwen3-VL` file is public and needs no token; the token is simply also
  accepted there.

> The private copy of this notebook carries the token inside the code cell instead of
> reading it from Secrets. Either way: keep the token private, and delete it if this
> notebook is ever shared or copied.

## How it behaves

- **Access check first.** Before any large transfer, every file is checked with a
  one-byte Range request against the pinned byte count, so a token without access fails
  in seconds instead of after 20 GiB.
- **Scratch.** `choose_scratch` measures free space on `/kaggle/temp`, then `/tmp`, then
  `/kaggle/working` and refuses to assume a fixed quota. The requirement is the largest
  file plus a **4 GiB** reserve, matching the reserve the same kit uses for staging, so
  only one weight is on disk at a time; each file is deleted right after its upload.
- **Upload.** One temporary directory per file, so the SDK uploads the real bytes
  through the link and never re-reads an already deleted file. The manifest goes last.
- **Checksums.** Each file is verified against the pinned SHA-256 before it is uploaded.
- **Visibility.** `DATASET_PUBLIC = False` submits a **private** Dataset, so the weights stay
  inside this account. The licence file is uploaded with them either way; Section 3 of
  the LTX-2.x Community License requires redistributed copies to carry it, and shipping
  it now means the Dataset stays compliant if it is ever made public.

Submission is not confirmation of completed processing. Attach the printed Dataset to
the GPU notebook via **Add Input -> Your Datasets** once Kaggle has processed it.
Original model licenses apply.
"""

MD2 = """## After the run

1. The cell prints `PRIVATE DATASET SUBMITTED: https://www.kaggle.com/datasets/<owner>/apex-ltx25-mv-<fingerprint>`.
2. Wait until Kaggle reports the Dataset processed.
3. Attach that one Dataset to the GPU notebook via **Add Input -> Your Datasets**, then
   point the model paths at `/kaggle/input/<dataset-slug>/`.

Every file here is an openly licensed model weight: the LTX-2.x Community License for the
Lightricks files and Apache-2.0 for the Qwen3-VL repackage. The music-video graph itself
is not part of this Dataset.
"""

CODE = f'''DATASET_OWNER = ""    # Your Kaggle username if authentication does not expose it.
DATASET_PUBLIC = False  # False -> private Dataset (the weights stay in your account).
HF_TOKEN = "{HF_TOKEN}"  # Gated repository: needs the token that accepted the licence.

from pathlib import Path
import base64, io, json, os, sys, zipfile, importlib, urllib.error, urllib.request

WORK = Path('/kaggle/working/apex-mv-dataset')
RUNTIME = WORK/'runtime'
RUNTIME.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode('{B64}'))) as archive:
    for name in archive.namelist():
        assert Path(name).name==name
        (RUNTIME/name).write_bytes(archive.read(name))
sys.path.insert(0,str(RUNTIME))
importlib.invalidate_caches()
for name in ('apex_common','apex_dataset','apex_check_dataset'):
    old=sys.modules.get(name)
    if old is not None and Path(getattr(old,'__file__','')).parent==RUNTIME:
        sys.modules.pop(name,None)

from apex_common import GIB, choose_scratch
from apex_dataset import authenticated_api, create_dataset

catalog = json.loads((RUNTIME/'apex_assets.json').read_text(encoding='utf-8'))

# The Hugging Face token travels in the notebook; a Kaggle secret of the same name wins.
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        pass
os.environ['HF_TOKEN'] = os.environ.get('HF_TOKEN') or HF_TOKEN
if not os.environ['HF_TOKEN']:
    raise SystemExit('No Hugging Face token. Add a Kaggle secret named HF_TOKEN '
                     '(Add-ons > Secrets > Add New), or use the private copy of this notebook.')
HF_HEADERS = {{'Authorization': 'Bearer '+os.environ['HF_TOKEN']}}

# Access check before anything large: one byte per file, sizes pinned in the catalogue.
for asset in catalog['assets']:
    request = urllib.request.Request(asset['source'], headers={{**HF_HEADERS, 'Range': 'bytes=0-0'}})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            response.read(1)
            content_range = response.headers.get('Content-Range', '')
    except urllib.error.HTTPError as error:
        raise SystemExit(
            'Hugging Face refused {{}}: HTTP {{}} {{}}\\n'
            'Accept the {catalog["repo"]} licence with the account that owns HF_TOKEN, then re-run. '
            'Nothing was downloaded.'.format(asset['name'], error.code, error.headers.get('X-Error-Message','')))
    total = int(content_range.split('/')[-1]) if content_range else None
    if total != asset['bytes']:
        raise SystemExit('Pinned size differs from upstream for {{}}: pinned {{}} bytes, upstream {{}} bytes. '
                         'Nothing was downloaded.'.format(asset['name'], asset['bytes'], total))
    print('Accessible and pinned:', asset['name'], asset['bytes'], 'bytes', flush=True)

licence = catalog['licence']
# The licence lives on GitHub, not on the gated repository. Send no Authorization
# header: GitHub answers 404, not 401, when it sees a bearer token it cannot use.
request = urllib.request.Request(licence['url'])
with urllib.request.urlopen(request, timeout=60) as response:
    catalogue_bytes = response.read()
import hashlib
if hashlib.sha256(catalogue_bytes).hexdigest() != licence['sha256']:
    raise SystemExit('The downloaded licence does not match the pinned checksum. Nothing was uploaded.')
licence_payload = {{'LICENSE-2_x': catalogue_bytes}}

api = authenticated_api()  # Resolve secrets before the SDK import; before downloads.
peak = max(a['bytes'] for a in catalog['assets'])
scratch = choose_scratch(peak+4*GIB, [Path('/kaggle/temp'), Path('/tmp'), Path('/kaggle/working')], 'apex-ltx25-mv-builder')
create_dataset(catalog, WORK/'saved-dataset', Path('/kaggle/input'), scratch/'download-cache',
                DATASET_OWNER, api, public=bool(DATASET_PUBLIC), licences=licence_payload)
'''

nb = {
    'nbformat': 4,
    'nbformat_minor': 5,
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
        'kaggle': {'isInternetEnabled': True, 'isGpuEnabled': False, 'accelerator': 'none'},
    },
    'cells': [
        {'cell_type': 'markdown', 'id': 'instructions', 'metadata': {}, 'source': MD.splitlines(keepends=True)},
        {'cell_type': 'code', 'id': 'run', 'execution_count': None, 'metadata': {}, 'outputs': [],
         'source': CODE.splitlines(keepends=True)},
        {'cell_type': 'markdown', 'id': 'after', 'metadata': {}, 'source': MD2.splitlines(keepends=True)},
    ],
}
NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')

check = json.loads(NB.read_text(encoding='utf-8'))
src = ''.join(''.join(c['source']) for c in check['cells'] if c['cell_type'] == 'code')
compile(src, 'cell', 'exec')
print('wrote', NB, NB.stat().st_size, 'bytes; code cell', len(src.splitlines()), 'lines; parses OK')
print('catalogue:', len(catalog['assets']), 'files,', TOTAL, 'bytes,', f'{TOTAL/GIB:.2f} GiB')
