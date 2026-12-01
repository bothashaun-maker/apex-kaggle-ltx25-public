# Apex LTX 2.5 music video on Kaggle

Two notebooks that render the Apex music-video workflow (ComfyUI graph
`LTX25_MV_v24`, 66 nodes / 143 links) on Kaggle GPUs.

| file | accelerator | what it does |
| --- | --- | --- |
| [`apex_mv_dataset.ipynb`](apex_mv_dataset.ipynb) | CPU (None) | builds one **private** Kaggle Dataset with the six pinned model files |
| [`apex_mv_runner.ipynb`](apex_mv_runner.ipynb) | GPU (T4 x2) | installs ComfyUI + the node packs, links the weights, starts ComfyUI behind a Cloudflare tunnel, waits for the film |

> **This is the public copy: no token is in these notebooks.** The LTX-2.5 repository is
> gated, so the Hugging Face token is read at run time from a Kaggle secret named
> `HF_TOKEN` (Add-ons -> Secrets -> Add New), or you skip it entirely by attaching the
> weights Dataset that `apex_mv_dataset.ipynb` builds.
> The private copy (`bothashaun-maker/apex-kaggle-ltx25`) is the same two notebooks with
> the token written into the code cell.

## Run order

1. `apex_mv_dataset.ipynb` once, on Kaggle with **Accelerator: None** and **Internet on**.
   It prints `PRIVATE DATASET SUBMITTED: https://www.kaggle.com/datasets/<owner>/apex-ltx25-mv-<fingerprint>`.
2. Wait until Kaggle reports that Dataset processed, then attach it to the GPU notebook
   (**Add Input -> Your Datasets**).
3. Attach your song and reference frames as a second input, or drop them into
   `ComfyUI/input/`. The workflow expects the song and 15 frames under
   `ChillSummer_20261113/`.
4. `apex_mv_runner.ipynb`, **Accelerator: GPU (T4 x2)**, Internet on. Run the cells in
   order. Cell 4 prints a `trycloudflare.com` link: open it, load `LTX_MusicVideo_v24`
   from the **Workflows** menu, press **Run**.
5. Cell 5 waits for the render and copies the film to `/kaggle/working/apex-mv/output/`.

The runner does not *require* the Dataset: cell 2 searches `/kaggle/input` at any depth
and downloads whatever it cannot find (pinned size and SHA-256, into `/kaggle/temp`).

## The six pinned files

Every file is verified by size **and** SHA-256 before it is linked into ComfyUI.

| file | bytes | sha256 | repository |
| --- | --- | --- | --- |
| `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` | 21,504,034,224 | `c4279eeff115cbeaca494bd2183e7d768c38fe85a184dc6afbb7159157c44334` | `Lightricks/LTX-2.5` @ `69ecadd4` (gated) |
| `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` | 15,372,969,374 | `6ce688a0aa98a5fa36a9f1e6c3f42152a498cc2b53ee8c15674c64244f91487f` | `Lightricks/LTX-2.5` @ `69ecadd4` (gated) |
| `ltx-2.5-video-vae-conv-bf16.safetensors` | 1,452,269,922 | `685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d` | `Lightricks/LTX-2.5` @ `69ecadd4` (gated) |
| `ltx-2.5-audio-vae-bf16.safetensors` | 364,866,540 | `c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5` | `Lightricks/LTX-2.5` @ `69ecadd4` (gated) |
| `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | 995,778,752 | `eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8` | `Lightricks/LTX-2.5` @ `69ecadd4` (gated) |
| `qwen3vl_4b_fp8_scaled.safetensors` | 5,242,467,968 | `54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094` | `Comfy-Org/Qwen3-VL` @ `02f0d3ee` (public, Apache-2.0) |

Total **44,932,386,780 B (41.85 GiB)**. The `LICENSE-2_x` from the LTX-2.x Community
License is uploaded alongside them, because Section 3 requires redistributed copies to
carry it.

### Deliberately not shipped

`LTX-2.3-OmniNFT-RL-Lora_bf16.safetensors` - the RL quality LoRA the graph enables at
strength 1.0 (its node is titled *OmniNFT quality - experimental on LTX 2.5*). It is a
quality nudge, not a structural requirement, so the runner sets that node to `None`.
The file itself is public (`Kijai/LTX2.3_comfy` -> `loras/`, 616,948,520 B, sha256
`204b491f76da5c7ef0998dee636b4db695a00d28729ebccfda8dfdc3c37df63c`) and was verified
against the LTX 2.5 transformer's own header: 1344/1344 target modules exist in the 2.5
DiT, rank 32, every shape matches. Attach it to the GPU notebook and the runner links
it and leaves the node as published.

## Pinned versions

| component | version | why |
| --- | --- | --- |
| ComfyUI | `v0.43.1` | the version the workflow was authored against (`cnr_id` ver `0.43.1`) |
| comfyui-frontend-package | `1.57.4` | pinned by ComfyUI `v0.43.1` |
| comfy-kitchen | `0.2.40` | pinned by ComfyUI `v0.43.1`; needed for `comfy kitchen attention` |
| comfyui-apex-artist | `v2.6.6` | the Apex nodes (`ApexMusicVideoPlan`, `ApexAudio`, `ApexTimelineEditor`, ...) |
| ComfyUI-KJNodes | `main` | `ImageResizeKJv2`, `VAELoaderKJ`, `GetNode`, `SetNode` |
| ComfyUI-PromptRelay | `main` + Apex patch | `PromptRelayEncode`, `PromptRelayAdvancedOptions` |
| ComfyUI-LTXVideo | `master` | `LTXVImgToVideoConditionOnly` |

After cloning, the runner applies Apex's LTX 2.5 compatibility patch to PromptRelay
(`custom_nodes/comfyui-apex-artist/scripts/apply_promptrelay_ltx25.py --apply`).

## Node dependencies

Every pack's own `requirements.txt` is installed, one package at a time so a single
package without a wheel cannot stop the rest:

```
aiofiles  jsonschema  pillow  color-matcher  matplotlib  mss  word2number
colour-science  diffusers  einops  huggingface_hub  kornia  ninja  openimageio
transformers  typing_extensions  opencv-python-headless
```

`opencv-python-headless` is installed on purpose (never the GUI build), and `libgl1` /
`libglib2.0-0` are installed for good measure. All of these have a wheel for
CPython 3.13 on manylinux x86_64, or are pure Python.

## Scripts

`build_apex_dataset_nb.py` and `build_apex_runner_nb.py` regenerate the notebooks from
the kit in `apex_kit/` and the workflow JSON. The kit is embedded in the notebooks, so
they run stand-alone.

```bash
APEX_HF_TOKEN=hf_... python build_apex_dataset_nb.py
python build_apex_runner_nb.py
```

## The public link

Cell 4 starts a Cloudflare **quick tunnel** (no account, random `*.trycloudflare.com`
name) - the same method the working JJP H3 notebook uses:

- `--protocol http2`, because cloudflared tries QUIC (UDP) first and Kaggle's network
  often blocks it;
- cloudflared's stdout is drained line by line, so the pipe never fills up;
- the link is only handed over after `Registered tunnel connection` appears **and** the
  name is in DNS (checked with Cloudflare's DNS-over-HTTPS, so no resolver caches a
  negative answer);
- quick tunnels are rate limited: `quick tunnel provisioning failed with status 429:
  Tunnelstore request failed`. The cell **retries** that (six attempts with backoff) and
  then keeps retrying in the background while ComfyUI stays up. The cell never dies on a
  tunnel failure - the server is still running on `127.0.0.1:8188` inside the session.

## Installing without git

Cell 1 clones the five repositories. If Kaggle allows HTTPS but not git's smart-HTTP
path, the same pinned ref is downloaded as a tarball from `codeload.github.com` instead
(verified for all five: ComfyUI `v0.43.1`, Apex `v2.6.6`, KJNodes `main`, PromptRelay
`main`, LTXVideo `master`). An existing folder is reused, so re-running the cell does not
re-download.

## Troubleshooting

| symptom | cause | fix |
| --- | --- | --- |
| `fatal: unable to access 'https://github.com/...': Could not resolve host: github.com` | the Kaggle session has **Internet: Off** (it is Off by default), so no external host resolves | cell 1 now probes five hosts first and prints this diagnosis instead of failing inside git; turn Internet on in the Settings panel and re-run the cell |
| `No dataset with manifest.json found` | the runner used to look for the manifest only in the top level of each attached folder | fixed: cell 2 now searches at any depth and downloads what is missing |
| `The install is missing node types: LTXVImgToVideoConditionOnly` | ComfyUI-LTXVideo imports `colour` (colour-science) at load time, so the whole pack failed to import | fixed: cell 1 installs every pack's requirements; if it ever happens again the runner prints the import errors from `comfyui.log` |
| `the folder is empty: Kaggle is still processing that Dataset` | the Dataset was attached before Kaggle finished processing it | wait for processing, or let cell 2 download the files |
| `quick tunnel provisioning failed with status 429` | Cloudflare rate limits account-less quick tunnels from Kaggle's shared addresses | cell 4 retries automatically and prints the link as soon as one is provisioned |
