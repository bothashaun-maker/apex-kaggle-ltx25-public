"""Bounded, standard-library-only file and process operations for the Apex LTX 2.5 kit.

Adapted from the JJP H3 camera kit (camera_common.py): same choose_scratch /
transfer / atomic_json behaviour, plus support for an authenticated Hugging Face
request and for assets whose upstream SHA-256 is not published.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request

GIB = 1024**3


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def valid(path, asset):
    """Size is always checked. The checksum is only checked when it is known."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size != asset['bytes']:
        return False
    expected = asset.get('sha256') or ''
    if not expected:
        return True
    return sha256(path) == expected


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2, default=str))
    temporary.replace(path)


def stop(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        process.wait(timeout=10)


def bounded(command, log, timeout, cwd=None, env=None):
    """The parent stays responsive even if a child blocks in a download or file read."""
    started = time.monotonic()
    with open(log, 'a', buffering=1) as stream:
        stream.write('\nCOMMAND: '+repr(list(map(str, command)))+'\n')
        process = subprocess.Popen(list(map(str, command)), cwd=cwd, env=env,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                elapsed = time.monotonic()-started
                if elapsed > timeout:
                    raise TimeoutError(f'Stage exceeded {timeout}s. Log: {log}')
                print(f'Stage running: {elapsed:.0f}s; log: {log}', flush=True)
                try:
                    process.wait(timeout=min(30, max(0.1, timeout-elapsed)))
                except subprocess.TimeoutExpired:
                    pass
            if process.returncode:
                with open(log, 'rb') as error_log:
                    error_log.seek(max(0, Path(log).stat().st_size-6000))
                    tail = error_log.read().decode(errors='replace')
                raise RuntimeError(f'Stage exited {process.returncode}. Log: {log}\n{tail}')
        finally:
            stop(process)


def transfer(asset, target, reserve=GIB):
    """Resumable verified download; caller additionally enforces a wall-time limit.

    The Hugging Face request carries the supplied headers (the LTX 2.5 repository is
    gated, so an Authorization header is required).
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    headers = dict(asset.get('headers') or {})
    if not headers and os.environ.get('HF_TOKEN'):
        # The catalogue is uploaded into the Dataset, so it never carries the token.
        headers['Authorization'] = 'Bearer '+os.environ['HF_TOKEN']
    if target.exists():
        if valid(target, asset):
            return target
        raise RuntimeError('Existing file failed checksum; preserved: '+str(target))
    partial = target.with_suffix(target.suffix+'.partial')
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == asset['bytes'] and valid(partial, asset):
            partial.replace(target)
            return target
        if offset >= asset['bytes']:
            raise RuntimeError('Invalid partial file preserved: '+str(partial))
        if shutil.disk_usage(target.parent).free < asset['bytes']-offset+reserve:
            raise RuntimeError('Not enough disk for '+target.name)
        request = urllib.request.Request(asset['source'], headers=headers)
        if offset:
            request.add_header('Range', f'bytes={offset}-')
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                resume = offset > 0 and response.status == 206
                if resume and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise RuntimeError('Unexpected download range')
                written = offset if resume else 0
                with partial.open('ab' if resume else 'wb') as destination:
                    for block in iter(lambda: response.read(8*1024**2), b''):
                        destination.write(block)
                        written += len(block)
                        if written > asset['bytes']:
                            raise RuntimeError('Download exceeded pinned file size')
            if not valid(partial, asset):
                if asset.get('sha256'):
                    raise RuntimeError('Download checksum mismatch: '+target.name)
                digest = sha256(partial)
                if digest:
                    asset['sha256'] = digest      # pin what was actually received
            partial.replace(target)
            return target
        except OSError:
            if attempt == 2:
                raise


def choose_scratch(required, roots, folder, reusable=()):
    """No assumed Kaggle quota. Never spread weights silently across mounts."""
    candidates = []
    for root in roots:
        root = Path(root)
        if root.exists() and os.access(root, os.W_OK):
            free = shutil.disk_usage(root).free
            candidates.append((free, root))
    for free, root in sorted(candidates, key=lambda row: row[0], reverse=True):
        # Reuse capacity only for exact named files. Integrity is checked by the bounded staging child.
        credit = sum(size for relative, size in reusable if (root/folder/relative).is_file()
                     and (root/folder/relative).stat().st_size == size)
        needed = max(4*GIB, required-credit)
        print(f'Scratch candidate {root}: {free/GIB:.2f} GiB free; need {needed/GIB:.2f} GiB after reusable local files', flush=True)
        if free >= needed:
            target = root/folder
            if target.is_symlink():
                raise RuntimeError('Owned scratch path must not be a symlink: '+str(target))
            target.mkdir(exist_ok=True)
            return target
    raise RuntimeError(f'No local scratch filesystem has {required/GIB:.2f} GiB free. '
                       'No GPU models were loaded. Restart a clean session or use a runtime with enough local disk; '
                       'attached Dataset storage is not writable scratch.')
