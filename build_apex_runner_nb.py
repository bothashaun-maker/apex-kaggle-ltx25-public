"""Build research/apex_mv_runner.ipynb - the Kag GPU runner for the Apex LTX 2.5 music video.

The notebook is self-contained: it embeds the PATreon v24 workflow (base64), clones
ComfyUI plus the four node packs the graph needs, applies Apex's LTX 2.5 PromptRelay
patch, links the weights from the Dataset, starts ComfyUI behind a Cloudflare tunnel
and harvests the rendered film.

Run:  python build_apex_runner_nb.py
"""
import base64
import io
import json
import os
import re
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
WORKFLOW = HERE / 'LTX25_MV_v24.json'
NB = HERE / 'apex_mv_runner.ipynb'

raw = WORKFLOW.read_bytes()
WF_B64 = base64.b64encode(raw).decode()
graph = json.loads(raw)
node_count = sum(len(s.get('nodes', [])) for s in graph.get('definitions', {}).get('subgraphs', [])) + len(graph['nodes'])

# The same kit the dataset builder uses: the pinned catalogue and the download helpers.
KIT = HERE / 'apex_kit'
blob = io.BytesIO()
with zipfile.ZipFile(blob, 'w', zipfile.ZIP_DEFLATED) as archive:
    for name in ('apex_common.py', 'apex_assets.json'):
        archive.write(KIT / name, name)
KIT_B64 = base64.b64encode(blob.getvalue()).decode()

# LTX-2.5 is gated, so the runner needs the same Hugging Face token.
# APEX_TOKEN_MODE=embed  -> the token is written into the notebook (private publishing)
# APEX_TOKEN_MODE=secrets -> no token in the notebook; it is read from Kaggle Secrets
TOKEN_MODE = os.environ.get('APEX_TOKEN_MODE', 'embed')
HF_TOKEN = os.environ.get('APEX_HF_TOKEN', '')
if not HF_TOKEN and TOKEN_MODE == 'embed':
    sibling = HERE / 'apex_mv_dataset.ipynb'
    if sibling.exists():
        found = re.search(r'hf_[A-Za-z0-9]{30,}', sibling.read_text(encoding='utf-8'))
        HF_TOKEN = found.group(0) if found else ''
if not HF_TOKEN and TOKEN_MODE == 'embed':
    raise SystemExit('Set APEX_HF_TOKEN, or build apex_mv_dataset.ipynb first so the token can be reused.')
if TOKEN_MODE == 'secrets':
    HF_TOKEN = ''

MD = """# Apex LTX 2.5 music video on Kaggle (GPU runner)

**GPU: T4 x2. Internet ON.** This notebook installs ComfyUI and the four node packs the
workflow needs, points them at the pinned LTX 2.5 weights, starts ComfyUI behind a
Cloudflare tunnel and waits for the finished film.

Source of truth: `github.com/bothashaun-maker/apex-kaggle-ltx25` (the private copy of this
notebook holds a live Hugging Face token; the public copy reads it from Kaggle Secrets).

## Order of work

Run the cells below in order. Nothing else is required.

- **Cell 2 finds the weights on its own.** It looks through everything attached under
  `/kaggle/input` — at any depth, by name and by `manifest.json` — and anything it cannot
  find it downloads itself (pinned size and SHA-256, into `/kaggle/temp`). So whether you
  attach the Dataset from `apex_mv_dataset.ipynb` or not, this notebook works.
- Attach your own media (the song and the reference frames) as a second input, or drop the
  files into the ComfyUI `input/` folder. Cell 3 tells you exactly which ones are missing.
- Cell 4 prints the Cloudflare link: open it, load `LTX_MusicVideo_v24` from the
  **Workflows** menu, press **Run**.
- Cell 5 waits for the render and copies the film to `/kaggle/working/apex-mv/output/`.

If you did build the Dataset, attach it with **Add Input -> Your Datasets** before
running cell 2: the weights are then read straight from `/kaggle/input` and nothing is
copied or downloaded.

> This notebook holds a live Hugging Face token (the LTX-2.5 repository is gated). Keep it
> private. If this is the public copy, the token is not in the notebook: add a Kaggle
> secret named `HF_TOKEN` (Add-ons -> Secrets -> Add New) instead, or attach the weights
> Dataset and nothing needs a token.

## If cell 2 complains

It prints what is actually attached, with file counts and byte totals, and then either
fixes it by downloading or tells you the one thing to do:

- *"the folder is empty: Kaggle is still processing that Dataset"* - wait for Kaggle to
  finish processing, then run the cell again; or let the cell download the weights
  instead.
- *"Not enough space"* - the download fallback needs about **42 GiB** of free scratch. The
  attached Dataset avoids that entirely, because Kaggle serves the files read-only.

## What the workflow needs

| node type | provided by |
| --- | --- |
| `comfy-core` (39 types: CFGGuider, KSamplerSelect, ModelAttentionBackend, StartLoop, EndLoop, ComfyMathExpression, TextGenerate, …) | ComfyUI {comfy_version} |
| `LTXVImgToVideoConditionOnly` | Lightricks/ComfyUI-LTXVideo |
| `ImageResizeKJv2`, `VAELoaderKJ`, `GetNode`, `SetNode` | kijai/ComfyUI-KJNodes |
| `PromptRelayEncode`, `PromptRelayAdvancedOptions` | kijai/ComfyUI-PromptRelay (+ Apex LTX 2.5 patch) |
| `Apex*` (ApexAudio, ApexTimelineEditor, ApexMusicVideoPlan, …) | ApexArtist/comfyui-apex-artist {apex_version} |

The workflow was authored against ComfyUI **{comfy_version}**; the pack attribution above
comes from each node's own `cnr_id`/`aux_id` in the workflow file, checked against the
actual node files of those repositories.

Four node types exist only in the browser and therefore have no backend class:
`Reroute` (ComfyUI frontend), `MarkdownNote` (the `comfyui-frontend-package` that
`{comfy_version}` pins, 1.57.4), and `GetNode`/`SetNode` (KJNodes' `web/js/setgetnodes.js`).
Cell 4 excludes them from the missing-node check for that reason.

## What the Dataset contains, and the one file left out

- `qwen3vl_4b_fp8_scaled.safetensors` — the scene-describing vision encoder, from
  `Comfy-Org/Qwen3-VL` (Apache-2.0, ungated). The name is identical to the one in the
  graph, so the workflow needs no patch. ComfyUI reads it as `QWEN3VL_4B` (it detects the
  DeepStack marker and a 2560-wide vision merger) and loads it through
  `comfy/text_encoders/qwen3vl.py`. The loader's `type` widget stays `minimax`, exactly as
  in the graph: that type has no special branch for a 4B file, so it falls through to the
  same generic `qwen3vl_4b` path the original took.
- **Left out on purpose:** `LTX-2.3-OmniNFT-RL-Lora_bf16.safetensors`, the RL quality LoRA
  the graph enables at strength 1.0 (its node is titled *OmniNFT quality - experimental on
  LTX 2.5*). It is a quality nudge, not a structural requirement, so the runner sets that
  node's first widget to `None` and renders without it. Cell 3 says so explicitly when it
  patches the graph.

If you ever want the creator's exact look, the file is public:
`Kijai/LTX2.3_comfy` → `loras/LTX-2.3-OmniNFT-RL-Lora_bf16.safetensors`
(616,948,520 B, sha256 `204b491f76da5c7ef0998dee636b4db695a00d28729ebccfda8dfdc3c37df63c`).
Attach it to this notebook in a second dataset and the runner links it automatically and
leaves the node as published. It was checked against the LTX 2.5 transformer's own header:
all 1344 target modules exist in the 2.5 DiT, rank 32, every shape matches.

## Practical limits

- The distilled int8 transformer is 21.5 GB and a T4 has 16 GB, so ComfyUI offloads
  part of the model to CPU RAM (the session has ~29 GB). Expect a 60-second clip to take
  well over an hour of wall clock. Render a short test first: set a small `frames`
  value in the workflow's `PrimitiveInt` nodes.
- `comfy kitchen attention` needs `comfy-kitchen` and an INT8-capable device. Cell 4
  checks whether ComfyUI offers it and falls back to `pytorch attention` if not.
- Kaggle sessions are 12 hours. The tunnel dies with the session; the saved film does
  not.

The PATreon workflow is used here as the creator published it. Keep this notebook
private.
"""

SETUP = r'''# --- 1. ComfyUI, the four node packs, FFmpeg -------------------------------------
import os, sys, json, shutil, subprocess, time, hashlib, re, tarfile, socket, urllib.error, urllib.request
from pathlib import Path

WORK = Path('/kaggle/working/apex-mv')
COMFY = WORK/'ComfyUI'
WORK.mkdir(parents=True, exist_ok=True)
COMFY_VERSION = '__COMFY_VERSION__'
APEX_VERSION = '__APEX_VERSION__'
APEX_REPO = 'https://github.com/ApexArtist/comfyui-apex-artist.git'
PACKS = [
    ('ComfyUI-KJNodes',       'https://github.com/kijai/ComfyUI-KJNodes.git',      'main'),
    ('ComfyUI-PromptRelay',   'https://github.com/kijai/ComfyUI-PromptRelay.git',  'main'),
    ('ComfyUI-LTXVideo',      'https://github.com/Lightricks/ComfyUI-LTXVideo.git','master'),
]

def run(cmd, cwd=None, check=True, env=None):
    print('$', ' '.join(str(c) for c in cmd), flush=True)
    result = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = (result.stdout or '').strip().splitlines()[-25:]
    print('\n'.join(tail), flush=True)
    if check and result.returncode:
        raise SystemExit(f'Command failed ({result.returncode}): {" ".join(str(c) for c in cmd)}')
    return result


# --- 0. Network preflight -------------------------------------------------------
# Kaggle only gives a session outbound internet when the notebook setting
# "Internet" is ON (and the account accepted the accelerated-internet terms).
# With it OFF, every external host fails exactly like this:
#     fatal: unable to access 'https://github.com/...': Could not resolve host: github.com
# That is a session setting, not a code problem, so say so before wasting a clone.

def probe(host):
    """'ok', or the reason the host is unreachable."""
    try:
        socket.getaddrinfo(host, 443)
    except OSError as error:
        return f'DNS failed: {error}'
    try:
        urllib.request.urlopen(f'https://{host}/', timeout=15).close()
        return 'ok'
    except urllib.error.HTTPError:      # a status line means the TLS connection worked
        return 'ok'
    except Exception as error:
        return f'HTTPS failed: {type(error).__name__}: {error}'


print('network check', flush=True)
results = {host: probe(host) for host in ('github.com', 'raw.githubusercontent.com',
                                          'pypi.org', 'huggingface.co', 'cloudflare-dns.com')}
for host, state in results.items():
    print(f'  {host:26s} {state}', flush=True)
print('  proxies from the environment:', {k: v for k, v in os.environ.items() if 'proxy' in k.lower()} or 'none', flush=True)

offline = [host for host, state in results.items() if state != 'ok']
if offline:
    raise SystemExit(
        '\n' + '=' * 74 +
        '\nThis Kaggle session has no outbound internet, so nothing can be installed.\n'
        + '\n'.join(f'  {host:26s} {results[host]}' for host in offline) +
        '\n\nFix it in the notebook editor, then re-run this cell from the top:'
        '\n  1. Settings panel (right side) -> Accelerator: GPU T4 x2'
        '\n  2. Settings panel -> Internet: ON   (it defaults to Off)'
        '\n  3. If it says "Provider integration required" or is greyed out: your Kaggle'
        '\n     account must accept the accelerated-internet terms once, at'
        '\n     kaggle.com -> Settings -> Accelerated Internet.'
        '\n  4. A GPU + internet session draws from the weekly accelerated quota; if the'
        '\n     banner says it is used up, wait for the weekly reset.'
        '\n\nNothing was downloaded, so nothing is half-installed. After turning Internet'
        '\non, run cell 1 again and it will continue from this point.\n' + '=' * 74)


def fetch_github(owner_repo, ref, destination):
    """Clone if git works, otherwise download the same commit as a tarball.

    Kaggle resolves most hosts, but git's smart-HTTP path is not always allowed while a
    plain HTTPS GET of codeload.github.com is, so the tarball is the fallback.
    """
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        print('already present:', destination, flush=True)
        return
    clone = run(['git', 'clone', '--depth', '1', '--branch', ref,
                 f'https://github.com/{owner_repo}.git', str(destination)], check=False)
    if clone.returncode == 0 and destination.exists() and any(destination.iterdir()):
        return
    if destination.exists():
        shutil.rmtree(destination)
    for kind in ('refs/tags', 'refs/heads'):
        url = f'https://codeload.github.com/{owner_repo}/tar.gz/{kind}/{ref}'
        archive = WORK/f'{destination.name}.tar.gz'
        try:
            urllib.request.urlretrieve(url, archive)
        except Exception as error:
            reason = getattr(error, 'reason', None) or error
            print(f'  {kind}: {type(error).__name__}: {reason}', flush=True)
            continue
        if not archive.exists() or archive.stat().st_size < 1024:
            archive.unlink(missing_ok=True)
            continue
        extract = WORK/f'.x_{destination.name}'
        extract.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as handle:
            handle.extractall(extract, filter='data')
        inner = [p for p in extract.iterdir() if p.is_dir()]
        if len(inner) != 1:
            shutil.rmtree(extract, ignore_errors=True)
            archive.unlink(missing_ok=True)
            continue
        inner[0].rename(destination)
        shutil.rmtree(extract, ignore_errors=True)
        archive.unlink(missing_ok=True)
        print(f'downloaded {owner_repo}@{ref} as a tarball -> {destination}', flush=True)
        return
    raise SystemExit(f'could not get {owner_repo}@{ref} by clone or tarball')


if not COMFY.exists():
    fetch_github('comfyanonymous/ComfyUI', COMFY_VERSION, COMFY)
    print('got ComfyUI', COMFY_VERSION, flush=True)
else:
    print('ComfyUI already present:', COMFY, flush=True)

run([sys.executable,'-m','pip','install','--quiet','-r',str(COMFY/'requirements.txt')], cwd=str(COMFY))
print('torch:', run([sys.executable,'-c','import torch;print(torch.__version__, torch.cuda.is_available())']).stdout.strip())

nodes = COMFY/'custom_nodes'
nodes.mkdir(parents=True, exist_ok=True)
if not (nodes/'comfyui-apex-artist').exists():
    fetch_github('ApexArtist/comfyui-apex-artist', APEX_VERSION, nodes/'comfyui-apex-artist')
for name, url, branch in PACKS:
    if not (nodes/name).exists():
        fetch_github(re.search(r'github\.com/([^/]+/[^/.]+)', url).group(1), branch, nodes/name)

# Every pack needs its own dependencies. ComfyUI-LTXVideo imports colour-science at
# load time (its HDR nodes), and one missing module kills the whole pack - which is
# why the node check in cell 4 said LTXVImgToVideoConditionOnly was missing.
# Install one package at a time so a single package without a wheel cannot stop the rest.
def requirements_of(folder):
    path = Path(folder)/'requirements.txt'
    if not path.exists():
        return []
    packages = []
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.split('#')[0].strip()
        if line:
            packages.append(line)
    return packages

wanted = []
for folder in [nodes/'comfyui-apex-artist'] + [nodes/name for name, _, _ in PACKS]:
    for package in requirements_of(folder):
        if package not in wanted:
            wanted.append(package)
# typing_extensions is imported directly by ComfyUI-PromptRelay; it only arrives as a
# transitive dependency of transformers, so ask for it by name.
for extra in ('typing_extensions',):
    if extra not in wanted:
        wanted.append(extra)
# Headless OpenCV only, and last: cv2 must never need an OpenGL/display stack.
wanted = [p for p in wanted if not p.lower().startswith('opencv-python')] + ['opencv-python-headless']
print('python packages to install:', wanted, flush=True)
failed = []
for package in wanted:
    result = run([sys.executable,'-m','pip','install','--quiet',package], check=False)
    if result.returncode:
        failed.append(package)
        print('   could not install:', package, flush=True)
print('installed', len(wanted)-len(failed), 'of', len(wanted), 'packages; failed:', failed or 'none', flush=True)
print('colour-science ->', run([sys.executable,'-c','import colour;print(colour.__version__)'], check=False).stdout.strip() or 'MISSING', flush=True)

# Apex's LTX 2.5 compatibility patch for PromptRelay (Gemma 4 alignment, guide masks).
patcher = nodes/'comfyui-apex-artist'/'scripts'/'apply_promptrelay_ltx25.py'
if patcher.exists():
    run([sys.executable,str(patcher),'--promptrelay',str(nodes/'ComfyUI-PromptRelay'),'--apply'], check=False)

# FFmpeg for the video nodes, and the OpenGL runtime that some OpenCV builds want.
if shutil.which('ffmpeg') is None:
    run(['apt-get','update','-qq'], check=False)
run(['apt-get','install','-y','-qq','ffmpeg','libgl1','libglib2.0-0'], check=False)
print('ffmpeg:', run(['bash','-lc','ffmpeg -version | head -1'], check=False).stdout.strip())
print('SETUP DONE', flush=True)
'''

MODELS = r'''# --- 2. Weights: find them in the attached inputs, download what is missing -----
import base64, hashlib, importlib, io, json, os, sys, zipfile
from pathlib import Path

WORK = Path('/kaggle/working/apex-mv')
COMFY = WORK/'ComfyUI'
HF_TOKEN = "__HF_TOKEN__"
# A Kaggle secret named HF_TOKEN wins over the value written into this notebook.
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        pass
os.environ['HF_TOKEN'] = os.environ.get('HF_TOKEN') or HF_TOKEN
if not os.environ['HF_TOKEN']:
    print('No Hugging Face token in this notebook or in the Kaggle secrets.')
    print('That is fine when the weights are attached as a Dataset; otherwise add a secret')
    print('named HF_TOKEN (Add-ons > Secrets > Add New) and re-run this cell.')

RUNTIME = WORK/'runtime'
RUNTIME.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode('__KIT_B64__'))) as archive:
    for name in archive.namelist():
        (RUNTIME/name).write_bytes(archive.read(name))
sys.path.insert(0, str(RUNTIME))
importlib.invalidate_caches()
old = sys.modules.get('apex_common')
if old is not None and Path(getattr(old, '__file__', '')).parent == RUNTIME:
    sys.modules.pop('apex_common', None)
from apex_common import GIB, choose_scratch, transfer

CATALOGUE = json.loads((RUNTIME/'apex_assets.json').read_text(encoding='utf-8'))
os.environ['HF_TOKEN'] = os.environ.get('HF_TOKEN') or HF_TOKEN

INPUT = Path('/kaggle/input')

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()

def describe_inputs():
    if not INPUT.exists():
        print('  /kaggle/input does not exist', flush=True)
        return
    directories = sorted(p for p in INPUT.iterdir() if p.is_dir())
    if not directories:
        print('  /kaggle/input is empty - no Dataset is attached', flush=True)
        return
    for directory in directories:
        files = [p for p in directory.rglob('*') if p.is_file()]
        size = sum(p.stat().st_size for p in files)
        print(f'  {directory.name}/  files={len(files)}  bytes={size:,}', flush=True)
        if not files:
            print('     -> the folder is empty: Kaggle is still processing that Dataset', flush=True)

print('attached inputs:', flush=True)
describe_inputs()

# 1. the manifest, wherever it happens to be
manifest_path = None
if INPUT.exists():
    for candidate in sorted(INPUT.rglob('manifest.json')):
        if candidate.is_file():
            manifest_path = candidate
            break
assets = CATALOGUE['assets']
if manifest_path is not None:
    print('manifest:', manifest_path, flush=True)
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('assets'):
            assets = manifest['assets']
            print('using the manifest asset list:', len(assets), 'files', flush=True)
    except Exception as error:
        print('manifest unreadable:', error, '- using the built-in catalogue', flush=True)
else:
    print('no manifest.json under /kaggle/input - using the built-in catalogue', flush=True)

# 2. locate every file we can, at any depth
present, missing = {}, []
for asset in assets:
    hit = None
    if INPUT.exists():
        for path in INPUT.rglob(asset['name']):
            if path.is_file():
                hit = path
                break
    if hit is None:
        missing.append(asset)
    else:
        present[asset['name']] = hit
print('found in the attached inputs:', len(present), 'of', len(assets), flush=True)
for name, path in present.items():
    print('   ', name, '->', path, flush=True)

# 3. download whatever is missing (the LTX files are gated, so the token is used)
if missing:
    need = sum(a['bytes'] for a in missing)
    print('MISSING:', [a['name'] for a in missing], flush=True)
    print(f'  fetching {need:,} bytes ({need/GIB:.2f} GiB) into scratch', flush=True)
    scratch = choose_scratch(need + 4*GIB, [Path('/kaggle/temp'), Path('/tmp'), Path('/kaggle/working')],
                              'apex-ltx25-mv-weights')
    print('  scratch:', scratch, flush=True)
    for asset in missing:
        target = scratch/'models'/asset['name']
        print('  downloading', asset['name'], f"({asset['bytes']/GIB:.2f} GiB)", flush=True)
        transfer(asset, target)
        present[asset['name']] = target

# 4. verify and link into ComfyUI
problems = []
for asset in assets:
    source = present.get(asset['name'])
    if source is None:
        problems.append(asset['name'] + ' (not available)')
        continue
    size = source.stat().st_size
    if size != asset['bytes']:
        problems.append(f"{asset['name']} (size {size:,} != {asset['bytes']:,})")
        continue
    if asset.get('sha256'):
        print('  verifying sha256', asset['name'], flush=True)
        if digest(source) != asset['sha256']:
            problems.append(asset['name'] + ' (checksum mismatch)')
            continue
    folder = asset.get('comfy_folder') or asset.get('repo_file', asset['file']).split('/')[0]
    target_dir = COMFY/'models'/folder
    target_dir.mkdir(parents=True, exist_ok=True)
    link = target_dir/asset['name']
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(Path(source).resolve())
    print('linked:', f'{folder}/{asset["name"]}', flush=True)

if problems:
    print('=' * 72, flush=True)
    print('NOT READY:', flush=True)
    for problem in problems:
        print('   ', problem, flush=True)
    print('attached inputs were:', flush=True)
    describe_inputs()
    print('Fix: open Add Input -> Your Datasets and attach the Dataset produced by')
    print('apex_mv_dataset.ipynb. It must be fully processed, otherwise its folder is')
    print('empty. This cell downloads any missing file by itself when the disk allows it.', flush=True)
    print('=' * 72, flush=True)
    raise SystemExit('Model weights are not ready. See the report above.')

# optional extra: the OmniNFT quality LoRA, if the user attached it
for name, folder in (('LTX-2.3-OmniNFT-RL-Lora_bf16.safetensors', 'loras/LTX'),):
    hits = [p for p in INPUT.rglob(name) if p.is_file()] if INPUT.exists() else []
    if hits:
        target_dir = COMFY/'models'/folder
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir/name
        if not target.exists():
            target.symlink_to(hits[0].resolve())
        print('optional linked:', target.relative_to(COMFY/'models'), flush=True)
    else:
        print('optional not attached (the graph node is switched off):', name, flush=True)

listing = {folder: sorted(p.name for p in (COMFY/'models'/folder).glob('*')) if (COMFY/'models'/folder).exists() else []
           for folder in ('diffusion_models', 'text_encoders', 'vae', 'latent_upscale_models', 'loras')}
print(json.dumps(listing, indent=1), flush=True)
'''

PREP = r'''# --- 3. The workflow, the media it expects, and the two optional nodes ---------
import base64, json, io, shutil
from pathlib import Path

WORK = Path('/kaggle/working/apex-mv')
COMFY = WORK/'ComfyUI'

WORKFLOW_JSON = WORK/'workflow'/'LTX_MusicVideo_v24.json'
WORKFLOW_JSON.parent.mkdir(parents=True, exist_ok=True)
WORKFLOW_JSON.write_bytes(base64.b64decode('__WORKFLOW_B64__'))
graph = json.loads(WORKFLOW_JSON.read_text(encoding='utf-8'))

def nodes_of(g):
    for n in g.get('nodes', []):
        yield n
    for s in g.get('definitions', {}).get('subgraphs', []):
        for n in s.get('nodes', []):
            yield n

# every file the graph wants, from node widget values
wanted_images, wanted_audio, wanted_models = [], [], []
for n in nodes_of(graph):
    t, w = n.get('type'), n.get('widgets_values') or []
    if t == 'LoadImage' and w:
        wanted_images.append(w[0])
    elif t == 'ApexAudio' and w:
        wanted_audio.append(w[0])
    elif t in ('UNETLoader','CLIPLoader','VAELoader','VAELoaderKJ','LatentUpscaleModelLoader','LoraLoaderModelOnly') and w:
        wanted_models.append(str(w[0]).replace('\\','/'))

# copy the user's media into ComfyUI/input
INPUT_DIR = COMFY/'input'
INPUT_DIR.mkdir(parents=True, exist_ok=True)
copied, missing = [], []
for relative in wanted_images + wanted_audio:
    source = None
    for base in sorted(p for p in Path('/kaggle/input').iterdir() if p.is_dir()) if Path('/kaggle/input').exists() else []:
        candidate = base/relative
        if candidate.is_file():
            source = candidate
            break
    if source is None:
        missing.append(relative)
        continue
    target = INPUT_DIR/relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copy2(source, target)
    copied.append(relative)

print('media copied :', len(copied))
for item in copied:
    print('   ', item)
print('media MISSING :', len(missing), '(add them to ComfyUI/input/ or attach them as a dataset)')
for item in missing:
    print('   ', item)
print()
print('model files the graph references:')
for item in sorted(set(wanted_models)):
    print('   ', item)

# LoRA: the OmniNFT quality LoRA is deliberately not shipped, so the node is switched off.
# If you attach the file yourself it is used as published.
lora_path = COMFY/'models'/'loras'/'LTX'/'LTX-2.3-OmniNFT-RL-Lora_bf16.safetensors'
lora_present = lora_path.exists()
patched = []
for n in nodes_of(graph):
    if n.get('type') == 'LoraLoaderModelOnly' and not lora_present and n.get('widgets_values'):
        values = list(n['widgets_values'])
        values[0] = 'None'
        n['widgets_values'] = values
        patched.append((n.get('title') or 'LoRA', 'switched off: the LoRA is not in the Dataset'))
if patched:
    WORKFLOW_JSON.write_text(json.dumps(graph, indent=1), encoding='utf-8')
    print('patched:', patched)
else:
    print('LoRA node left as published:', lora_path if lora_present else 'file absent')

# also drop it into ComfyUI's workflow menu
user_workflows = COMFY/'user'/'default'/'workflows'
user_workflows.mkdir(parents=True, exist_ok=True)
shutil.copy2(WORKFLOW_JSON, user_workflows/'LTX_MusicVideo_v24.json')
print('workflow written:', WORKFLOW_JSON, WORKFLOW_JSON.stat().st_size, 'bytes')
print('workflow also in the Workflows menu:', user_workflows/'LTX_MusicVideo_v24.json')
'''

START = r'''# --- 4. Start ComfyUI, verify every node type, open a tunnel -------------------
import json, os, re, signal, subprocess, sys, time, urllib.request
from pathlib import Path

WORK = Path('/kaggle/working/apex-mv')
COMFY = WORK/'ComfyUI'

COMFY_PORT = 8188
LOG = WORK/'comfyui.log'

def stop_previous(name):
    """Stop a process this notebook started earlier, so re-running this cell is clean."""
    pidfile = WORK/(name + '.pid')
    if not pidfile.exists():
        return
    try:
        old = int(pidfile.read_text().strip())
    except (ValueError, OSError):
        pidfile.unlink(missing_ok=True)
        return
    for sig in (signal.SIGTERM, getattr(signal, 'SIGKILL', signal.SIGTERM)):
        try:
            os.kill(old, sig)
        except (ProcessLookupError, PermissionError, OSError):
            break
        time.sleep(3)
        try:
            os.kill(old, 0)
        except (ProcessLookupError, OSError):
            break
    pidfile.unlink(missing_ok=True)
    print('stopped the previous', name, 'process', old, flush=True)


# A ComfyUI from an earlier run of this cell must not survive: it would keep port 8188
# and answer with the old code, which is exactly how a fix looks like it did not work.
stop_previous('comfy')
stop_previous('cloudflared')
for _ in range(30):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{COMFY_PORT}/system_stats', timeout=2):
            time.sleep(2)
    except Exception:
        break

env = dict(os.environ)
env['PYTHONUNBUFFERED'] = '1'
args = [sys.executable, 'main.py', '--listen', '127.0.0.1', '--port', str(COMFY_PORT), '--disable-auto-launch']
if os.environ.get('COMFY_LOWVRAM', '1') == '1':
    args += ['--lowvram', '--reserve-vram', '1']
print('starting:', ' '.join(args), flush=True)
handle = open(LOG, 'w', buffering=1)
process = subprocess.Popen(args, cwd=str(COMFY), stdout=handle, stderr=subprocess.STDOUT, env=env,
                           start_new_session=True)
(WORK/'comfy.pid').write_text(str(process.pid))

def comfy(path, timeout=30):
    with urllib.request.urlopen(f'http://127.0.0.1:{COMFY_PORT}'+path, timeout=timeout) as response:
        return json.load(response)

ready = False
for _ in range(240):
    try:
        stats = comfy('/system_stats')
        ready = True
        break
    except Exception:
        if process.poll() is not None:
            print(LOG.read_text()[-4000:])
            raise SystemExit('ComfyUI exited during start-up')
        time.sleep(2)
if not ready:
    raise SystemExit('ComfyUI did not answer in time; see ' + str(LOG))
print('ComfyUI is up. devices:', json.dumps(stats.get('devices', []))[:400], flush=True)

# every node type the workflow uses must exist in this install
info = comfy('/object_info')
FRONTEND_ONLY = {'Reroute', 'MarkdownNote', 'GetNode', 'SetNode'}   # no backend class, by design
used = set()
for n in nodes_of(graph):
    used.add(n.get('type'))
missing = sorted(t for t in used
                 if t and t not in info and t not in FRONTEND_ONLY
                 and not re.fullmatch(r'[0-9a-f-]{36}', t))   # uuid = subgraph instance
print('node types used:', len(used),
      '| backend types missing from this install:', missing or 'none', flush=True)
if missing:
    print('import failures in the ComfyUI log:', flush=True)
    for line in LOG.read_text(encoding='utf-8', errors='replace').splitlines():
        if ('Cannot import' in line or 'ModuleNotFoundError' in line
                or 'IMPORT FAILED' in line or 'ImportError' in line):
            print('   ', line.strip()[:200], flush=True)
    raise SystemExit('The install is missing node types: ' + ', '.join(missing)
                     + '. Run cell 1 again: it installs each pack\'s own dependencies.')

# comfy kitchen attention is only offered on some devices
kitchen = 'comfy kitchen attention' in json.dumps(info.get('ModelAttentionBackend', {}))
if not kitchen:
    for n in nodes_of(graph):
        if n.get('type') == 'ModelAttentionBackend' and n.get('widgets_values'):
            n['widgets_values'] = ['pytorch attention']
            print('patched ModelAttentionBackend -> pytorch attention (comfy kitchen unavailable here)')
    WORKFLOW_JSON.write_text(json.dumps(graph, indent=1), encoding='utf-8')
    shutil.copy2(WORKFLOW_JSON, user_workflows/'LTX_MusicVideo_v24.json')
else:
    print('comfy kitchen attention is available', flush=True)

# --- Public link: Cloudflare quick tunnel, the method that works on Kaggle ------
# cloudflared tries QUIC (UDP) first, which Kaggle's network often blocks, so the
# protocol is forced to http2. The link only works once cloudflared has registered a
# connection with Cloudflare's edge AND the random *.trycloudflare.com name is in
# DNS; a browser that asks before that caches the "not found" answer for minutes.
# Quick tunnels are also rate limited (HTTP 429) from Kaggle's shared addresses,
# so provisioning is retried. The server stays up whatever happens.
import atexit, json, stat, threading

tunnel_log = WORK/'cloudflared.log'

def dns_published(host):
    """Ask Cloudflare's DNS-over-HTTPS directly: no resolver caches a negative answer."""
    try:
        request = urllib.request.Request(f'https://cloudflare-dns.com/dns-query?name={host}&type=A',
                                         headers={'accept': 'application/dns-json'})
        return bool(json.loads(urllib.request.urlopen(request, timeout=8).read()).get('Answer'))
    except Exception:
        return None

CLOUDFLARED = '/tmp/cloudflared'
if not Path(CLOUDFLARED).exists():
    urllib.request.urlretrieve('https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64',
                               CLOUDFLARED)
    os.chmod(CLOUDFLARED, os.stat(CLOUDFLARED).st_mode | stat.S_IEXEC)
    print('downloaded cloudflared', flush=True)

def start_tunnel(port, attempts=6, wait_per_attempt=90):
    """Returns {'url','registered','ready','log'} and never raises."""
    for attempt in range(1, attempts + 1):
        process = subprocess.Popen([CLOUDFLARED, 'tunnel', '--url', f'http://127.0.0.1:{port}',
                                    '--no-autoupdate', '--protocol', 'http2'],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                   start_new_session=True)
        atexit.register(process.kill)
        (WORK/'cloudflared.pid').write_text(str(process.pid))
        lines = []
        with open(tunnel_log, 'a', encoding='utf-8') as sink:
            def drain():
                for line in process.stdout:      # keep draining so cloudflared never blocks on a full pipe
                    line = line.rstrip()
                    lines.append(line)
                    sink.write(line + '\n')
                    sink.flush()
            threading.Thread(target=drain, daemon=True).start()

            url = None
            registered_at = None
            deadline = time.time() + wait_per_attempt
            while time.time() < deadline and process.poll() is None:
                time.sleep(2)
                joined = '\n'.join(lines)
                match = re.search(r'https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com', joined)
                if match:
                    url = match.group(0)
                if 'Registered tunnel connection' in joined and registered_at is None:
                    registered_at = time.time()
                if url and registered_at:
                    break

        state = {'url': url, 'registered': bool(registered_at), 'ready': False, 'log': lines[-12:]}
        if url and registered_at:
            host = url.split('//', 1)[1]
            published = None
            waited = 0
            while waited < 60:
                published = dns_published(host)
                if published:                 # the name is published: the link will resolve
                    break
                if published is None and waited >= 15:
                    # the lookup itself is unavailable (not a negative answer): never
                    # block the link on it
                    published = True
                    break
                time.sleep(3)
                waited += 3
            state['ready'] = bool(published)
            state['dns'] = 'published' if published is True else ('not published yet' if published is False else 'unknown')
            return state
        try:
            process.kill()
        except Exception:
            pass
        rate_limited = any('429' in line or 'Tunnelstore request failed' in line for line in lines)
        print(f'  attempt {attempt}/{attempts}: ' + ('HTTP 429, rate limited' if rate_limited else 'no link yet'), flush=True)
        for line in lines[-3:]:
            print('     ', line[:170], flush=True)
        time.sleep(min(8 * attempt, 40))
    return {'url': None, 'registered': False, 'ready': False, 'log': []}

tunnel = start_tunnel(COMFY_PORT)
print('=' * 70, flush=True)
if tunnel.get('url'):
    print('COMFYUI:', tunnel['url'], flush=True)
    if tunnel.get('ready'):
        print('Ready: the tunnel is registered and the name is published in DNS.', flush=True)
    else:
        print('The name is not in DNS yet. Wait a minute before opening the link.', flush=True)
    print('Load "LTX_MusicVideo_v24" from the Workflows menu, then press Run.', flush=True)
else:
    print('No Cloudflare link yet: quick tunnels are rate limited from Kaggle (HTTP 429).', flush=True)
    print('ComfyUI is still running in this session on 127.0.0.1:8188.', flush=True)
    print('A retry loop keeps running in the background; the link is printed here when it works.', flush=True)

    def keep_trying():
        while True:
            time.sleep(90)
            result = start_tunnel(COMFY_PORT, attempts=1, wait_per_attempt=90)
            if result.get('url'):
                print('CLOUDFLARE LINK READY:', result['url'], flush=True)
                return
    threading.Thread(target=keep_trying, daemon=True).start()
print('=' * 70, flush=True)
print('comfy pid', process.pid, flush=True)
'''

HARVEST = r'''# --- 5. Wait for the film, copy it out ---------------------------------------
import os, shutil, subprocess, time
from pathlib import Path

WORK = Path('/kaggle/working/apex-mv')
COMFY = WORK/'ComfyUI'
LOG = WORK/'comfyui.log'
OUTPUT = COMFY/'output'
target_dir = WORK/'output'
target_dir.mkdir(parents=True, exist_ok=True)

previous = {p: p.stat().st_mtime for p in OUTPUT.rglob('*.mp4')} if OUTPUT.exists() else {}
print('watching', OUTPUT, flush=True)
found = None
for _ in range(int(os.environ.get('RENDER_WAIT_MINUTES', '180')) * 2):
    time.sleep(30)
    if not OUTPUT.exists():
        continue
    for path in OUTPUT.rglob('*.mp4'):
        stamp = path.stat().st_mtime
        if previous.get(path) != stamp and stamp > time.time() - 60:
            size = path.stat().st_size
            if size > 1024:
                found = path
                break
    if found:
        break
    if process.poll() is not None:
        print('ComfyUI is no longer running; last log lines:', flush=True)
        print(LOG.read_text()[-3000:], flush=True)
        break
if found is None:
    print('No finished mp4 yet. The render may still be running - rerun this cell later.', flush=True)
else:
    destination = target_dir/found.name
    shutil.copy2(found, destination)
    print('finished film:', destination, destination.stat().st_size, 'bytes', flush=True)
    info = subprocess.run(['bash','-lc',f"ffprobe -v error -show_entries format=duration,size -of default=nw=1 '{destination}'"],
                          text=True, capture_output=True)
    print(info.stdout or info.stderr, flush=True)
    print('Also keep the ComfyUI output folder in /kaggle/working for the session.', flush=True)
'''

nb = {
    'nbformat': 4,
    'nbformat_minor': 5,
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
        'kaggle': {'isInternetEnabled': True, 'isGpuEnabled': True, 'accelerator': 'gpu'},
    },
    'cells': [
        {'cell_type': 'markdown', 'id': 'instructions', 'metadata': {}, 'source': MD.splitlines(keepends=True)},
        {'cell_type': 'code', 'id': 'setup', 'execution_count': None, 'metadata': {}, 'outputs': [],
         'source': SETUP.replace('__COMFY_VERSION__', 'v0.43.1').replace('__APEX_VERSION__', 'v2.6.6').splitlines(keepends=True)},
        {'cell_type': 'code', 'id': 'models', 'execution_count': None, 'metadata': {}, 'outputs': [],
         'source': MODELS.replace('__KIT_B64__', KIT_B64)
                          .replace('__HF_TOKEN__', HF_TOKEN).splitlines(keepends=True)},
        {'cell_type': 'code', 'id': 'prep', 'execution_count': None, 'metadata': {}, 'outputs': [],
         'source': PREP.replace('__WORKFLOW_B64__', WF_B64).splitlines(keepends=True)},
        {'cell_type': 'code', 'id': 'start', 'execution_count': None, 'metadata': {}, 'outputs': [],
         'source': START.splitlines(keepends=True)},
        {'cell_type': 'code', 'id': 'harvest', 'execution_count': None, 'metadata': {}, 'outputs': [],
         'source': HARVEST.splitlines(keepends=True)},
    ],
}
NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')

check = json.loads(NB.read_text(encoding='utf-8'))
for cell in check['cells']:
    if cell['cell_type'] == 'code':
        compile(''.join(cell['source']), cell['id'], 'exec')
print('wrote', NB, f'{NB.stat().st_size/1024:.0f} KiB')
print('workflow embedded:', len(WF_B64), 'base64 chars;', node_count, 'nodes in the graph')
print('all code cells parse')
