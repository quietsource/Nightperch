"""Unified Open Generation Python worker (managed inside runtimes/py-env via uv).
Communicates via JSON lines over stdout. Never modifies global Python.

The model's own metadata decides how it is loaded, and each pipeline is only given the
arguments it accepts. Repository code is never executed (no trust_remote_code).
"""
import inspect
import json
import os
import sys
import traceback


def emit(obj):
    print(json.dumps(obj), flush=True)


def load_image(path):
    if not path or not os.path.isfile(path):
        return None
    from PIL import Image
    return Image.open(path).convert("RGB")


def get_device():
    import torch
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def place(pipe, req, device, heavy=False):
    """Keep the model on the card, or stream it through when asked to or when it is a big one."""
    if device == "cuda" and (req.get("offload_to_cpu") or heavy) and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
        return pipe
    return pipe.to(device)


def accepted(fn, wanted):
    params = inspect.signature(fn).parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return {k: v for k, v in wanted.items() if v is not None}
    return {k: v for k, v in wanted.items() if v is not None and k in params}


def save_audio(path, audio, rate):
    import numpy as np
    import soundfile as sf
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    if audio.ndim == 2 and audio.shape[0] <= 8 < audio.shape[1]:
        audio = audio.T
    sf.write(path, audio, int(rate))


def export_mesh(mesh, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mesh.export(path)


def report_steps(pipe):
    """Report sampling steps through the progress bar every diffusers pipeline draws."""
    original = pipe.progress_bar
    used = []

    def progress_bar(iterable=None, total=None):
        if used:
            return original(iterable=iterable, total=total)
        used.append(True)
        if iterable is not None:
            count = len(iterable)

            def walk():
                for i, item in enumerate(original(iterable=iterable)):
                    yield item
                    emit({"step": i + 1, "total": count})

            return walk()
        bar = original(total=total)
        update, done = bar.update, [0]

        def counted(n=1):
            update(n)
            done[0] += n
            emit({"step": done[0], "total": total})

        bar.update = counted
        return bar

    pipe.progress_bar = progress_bar


def run_diffusers(req):
    import torch
    from diffusers import DiffusionPipeline

    device, dtype = get_device()
    model = req["model_path"] or req["repo_id"]
    kind, out_path = req["kind"], req["output_path"]
    emit({"stage": f"Loading pipeline on {device}…"})
    kwargs = {"torch_dtype": dtype}
    if os.path.isdir(model):
        names = [f for _, _, fs in os.walk(model) for f in fs]
        if any(".fp16." in n for n in names):
            kwargs["variant"] = "fp16"
    try:
        pipe = DiffusionPipeline.from_pretrained(model, **kwargs)
    except (ValueError, OSError):
        if not kwargs.pop("variant", None):
            raise
        pipe = DiffusionPipeline.from_pretrained(model, **kwargs)
    name = type(pipe).__name__
    shape = name.startswith("ShapE")
    size_on_disk = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(model) for f in fs) if os.path.isdir(model) else 0
    heavy = device == "cuda" and size_on_disk > 0.7 * torch.cuda.get_device_properties(0).total_memory
    pipe = place(pipe, req, device, heavy)

    steps = int(req.get("steps") or 25)
    if shape:
        steps = max(steps, 48)
    params = inspect.signature(pipe.__call__).parameters

    report_steps(pipe)

    image = load_image(req.get("source_image"))
    if image is None and "image" in params and params["image"].default is inspect.Parameter.empty:
        raise RuntimeError(f"{name} animates a picture: choose a source image.")
    cfg = float(req.get("cfg") or 0)
    wanted = {
        "prompt": req["prompt"] or None,
        "negative_prompt": req.get("negative_prompt") or None,
        "image": image,
        "num_inference_steps": steps,
        "guidance_scale": max(cfg, 15.0) if shape else cfg,
        "generator": torch.Generator(device="cpu").manual_seed(int(req.get("seed") or 0)),
    }
    if kind in ("image", "video"):
        wanted["width"] = int(req.get("width") or 0) or None
        wanted["height"] = int(req.get("height") or 0) or None
    if kind == "video":
        wanted["num_frames"] = int(req.get("frames") or 25)
    if kind == "audio":
        seconds = float(req.get("duration_secs") or 8)
        wanted["audio_end_in_s"] = seconds
        wanted["audio_length_in_s"] = seconds
    if shape:
        wanted["output_type"] = "mesh"

    emit({"stage": f"Generating {'3D mesh' if kind == '3d' else kind}…"})
    out = pipe(**accepted(pipe.__call__, wanted))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if kind == "3d":
        import trimesh
        mesh = (getattr(out, "meshes", None) or getattr(out, "images", None) or [None])[0]
        if shape:
            faces = mesh.faces.cpu().numpy()
            colors = None
            channels = getattr(mesh, "vertex_channels", None)
            if channels:
                import numpy as np
                colors = np.stack([channels[c].cpu().numpy() for c in "RGB"], axis=1)
            mesh = trimesh.Trimesh(mesh.verts.cpu().numpy(), faces, vertex_colors=colors)
        if not isinstance(mesh, trimesh.Trimesh):
            raise RuntimeError(f"{name} did not return a mesh.")
        export_mesh(mesh, out_path)
    elif kind == "video":
        from diffusers.utils import export_to_video
        frames = out.frames[0] if hasattr(out, "frames") else out.images
        export_to_video(frames, out_path, fps=int(req.get("fps") or 16))
    elif kind == "audio":
        audio = out.audios[0]
        if hasattr(audio, "cpu"):
            audio = audio.float().cpu().numpy()
        rate = getattr(getattr(pipe, "vae", None), "sampling_rate", None)
        rate = rate or getattr(getattr(getattr(pipe, "vocoder", None), "config", None), "sampling_rate", None)
        save_audio(out_path, audio, rate or 16000)
    else:
        out.images[0].save(out_path)
    emit({"done": out_path})


def run_transformers(req):
    import torch
    from transformers import pipeline, set_seed

    device, _ = get_device()
    model = req["model_path"] or req["repo_id"]
    speech = req.get("subtype") == "speech"
    emit({"stage": f"Loading model on {device}…"})
    task = "text-to-speech" if speech else "text-to-audio"
    synth = pipeline(task, model=model, device=0 if device == "cuda" else -1)
    set_seed(int(req.get("seed") or 0) % (2**32))
    emit({"stage": "Synthesizing speech…" if speech else "Generating audio…"})
    extra = {}
    if getattr(synth.model.config, "model_type", "").startswith("musicgen"):
        # MusicGen makes about 50 tokens per second of sound, up to 30 seconds
        tokens = int(min(float(req.get("duration_secs") or 8), 30.0) * 50)
        from transformers import StoppingCriteria, StoppingCriteriaList

        class Report(StoppingCriteria):
            made = 0

            def __call__(self, input_ids, scores, **kwargs):
                self.made += 1
                if self.made % 10 == 0 or self.made == tokens:
                    emit({"step": min(self.made, tokens), "total": tokens})
                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

        extra["generate_kwargs"] = {
            "max_new_tokens": tokens,
            "do_sample": True,
            "stopping_criteria": StoppingCriteriaList([Report()]),
        }
    with torch.inference_mode():
        res = synth(req["prompt"], **extra)
    os.makedirs(os.path.dirname(req["output_path"]), exist_ok=True)
    save_audio(req["output_path"], res["audio"], res["sampling_rate"])
    emit({"done": req["output_path"]})


# transformers 5 renamed the attention weights inside DINOv2; checkpoints keep the old names
DINO_NAMES = (
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.output.dense.", ".attention.o_proj."),
)


def match_names(module_class):
    """Let a module load a checkpoint written with the other naming, whichever the library uses."""
    original = module_class.load_state_dict

    def load_state_dict(self, state, *args, **kwargs):
        wanted = set(self.state_dict())
        renamed = {}
        for key, value in state.items():
            for old, new in DINO_NAMES:
                if key not in wanted:
                    other = key.replace(old, new)
                    key = other if other in wanted else key
            renamed[key] = value
        return original(self, renamed, *args, **kwargs)

    module_class.load_state_dict = load_state_dict


def run_hunyuan3d(req):
    import torch
    sys.path.insert(0, req["code_dir"])
    from hy3dshape.models.conditioner import SingleImageEncoder
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    match_names(SingleImageEncoder)

    device, _ = get_device()
    if device == "cpu":
        raise RuntimeError("Hunyuan3D needs an NVIDIA or Apple GPU.")
    root = req["model_path"]
    found = [(r, f) for r, _, fs in os.walk(root) for f in fs if f.startswith("model") and f.endswith((".ckpt", ".safetensors"))]
    if not found:
        raise FileNotFoundError(f"No checkpoint in {root}")
    folder, ckpt = found[0]
    config = os.path.join(folder, "config.yaml")
    # 2.0 releases name their package differently; the classes are the same
    with open(config, "r", encoding="utf-8") as f:
        text = f.read()
    if "hy3dgen.shapegen" in text:
        config = os.path.join(folder, "config.hy3dshape.yaml")
        with open(config, "w", encoding="utf-8") as f:
            f.write(text.replace("hy3dgen.shapegen", "hy3dshape"))

    image = load_image(req.get("source_image"))
    if image is None:
        raise RuntimeError("Hunyuan3D builds from a picture: choose a source image.")
    emit({"stage": "Removing the background…"})
    from rembg import remove
    image = remove(image.convert("RGB"), bgcolor=[255, 255, 255, 0])

    emit({"stage": f"Loading 3D model on {device}…"})
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
        os.path.join(folder, ckpt), config, device=device, dtype=torch.float16, use_safetensors=ckpt.endswith(".safetensors")
    )
    if device == "cuda" and (req.get("offload_to_cpu") or torch.cuda.get_device_properties(0).total_memory < 11 * 2**30):
        pipe.enable_model_cpu_offload()
    steps = max(int(req.get("steps") or 30), 20)

    def on_step(index, _t, _out):
        emit({"step": index + 1, "total": steps})

    emit({"stage": "Generating 3D shape…"})
    mesh = pipe(
        image=image,
        num_inference_steps=steps,
        octree_resolution=380 if not req.get("offload_to_cpu") else 256,
        generator=torch.Generator(device="cpu").manual_seed(int(req.get("seed") or 0)),
        callback=on_step,
        callback_steps=1,
    )[0]
    if mesh is None:
        raise RuntimeError("No surface came out. Try a clearer picture of a single object.")
    emit({"stage": "Cleaning up the mesh…"})
    from hy3dshape.postprocessors import DegenerateFaceRemover, FaceReducer, FloaterRemover
    mesh = DegenerateFaceRemover()(FloaterRemover()(mesh))
    mesh = FaceReducer()(mesh, max_facenum=40000)
    export_mesh(mesh, req["output_path"])
    emit({"done": req["output_path"]})


RUNNERS = {"diffusers": run_diffusers, "transformers": run_transformers, "hunyuan3d": run_hunyuan3d}


def main():
    if len(sys.argv) < 2:
        emit({"error": "Missing request payload path"})
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        req = json.load(f)
    try:
        RUNNERS[req["engine"]](req)
    except BaseException as exc:
        emit({"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2000:]})
        sys.exit(1)


if __name__ == "__main__":
    main()
