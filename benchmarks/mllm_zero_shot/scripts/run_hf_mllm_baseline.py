"""Run a Hugging Face MLLM baseline over an inference manifest.

This generic runner lets each experiment choose a model by spec via
``--model-id`` and ``--backend`` while keeping the inference conditions shared:
4bit NF4 by default, deterministic decoding, JSON-only schema, retry, and the
same manifest/metrics file contracts.

Supported backend modes:
* ``auto``: try common Transformers multimodal generation classes.
* ``automl``: ``AutoModelForMultimodalLM``.
* ``image_text_to_text``: ``AutoModelForImageTextToText``.
* ``llava_onevision``: ``LlavaOnevisionForConditionalGeneration``.
* ``auto_model``: trust-remote-code ``AutoModel`` with processor chat template.
* ``internvl_chat``: trust-remote-code InternVL ``AutoModel.chat`` API.
* ``minicpm_chat``: trust-remote-code ``AutoModel.chat`` style API.

The script does not compute metrics. The paper runs are launched by
scripts/reproduce_table3.sh.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections import defaultdict
from typing import Any

from PIL import Image

from common import read_jsonl, write_jsonl


DEFAULT_MODEL_ID = "Qwen/Qwen3.5-4B"


class LoadedModel:
    def __init__(self, model, processor=None, tokenizer=None, backend: str = "unknown"):
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer
        self.backend = backend


def extract_json_object(text: str) -> str | None:
    """Return the first balanced JSON object in ``text``."""
    if "```json" in text:
        start = text.index("```json") + len("```json")
        end = text.find("```", start)
        if end == -1:
            end = len(text)
        return text[start:end].strip()

    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def validate_estimate(obj: dict[str, Any]) -> dict[str, float]:
    allowed = {"total_mass_g", "total_energy_kcal"}
    missing = allowed - set(obj)
    if missing:
        raise ValueError(f"missing keys: {sorted(missing)}")
    extra = set(obj) - allowed
    if extra:
        raise ValueError(f"extra keys: {sorted(extra)}")
    mass = float(obj["total_mass_g"])
    kcal = float(obj["total_energy_kcal"])
    if mass < 0 or kcal < 0:
        raise ValueError("total_mass_g and total_energy_kcal must be non-negative")
    return {"total_mass_g": mass, "total_energy_kcal": kcal}


def _torch_dtype(dtype_name: str):
    import torch

    return {
        "auto": "auto",
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }[dtype_name]


DEFAULT_VISION_SKIP_MODULES = ["vision_model", "vision_tower", "visual", "model.visual", "mlp1"]


def _model_kwargs(dtype_name: str, trust_remote_code: bool, quantization: str,
                  skip_modules: list[str] | None = None) -> dict:
    import torch

    dtype = _torch_dtype(dtype_name)
    kwargs: dict[str, Any] = {"device_map": "auto", "trust_remote_code": trust_remote_code}
    if quantization == "4bit":
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError("4bit quantization requires transformers BitsAndBytesConfig") from exc
        compute_dtype = torch.bfloat16 if dtype == "auto" else dtype
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
            # Keep the vision tower and the vision->LLM projector OUT of 4bit.
            # The "uniform 4bit" policy means a 4bit *LLM*; quantizing the
            # ViT corrupts visual features (InternVL3.5-38B: a blanket 4bit
            # config quantized all 180 vision_model Linear layers + mlp1
            # projector and it returned mass=0/kcal=0 for ~80% of images).
            #
            # NOTE on matching: transformers' should_convert_module() skips a
            # module only if a pattern matches at the START of its full name
            # (re.match prefix), or the name ends with the pattern, or a regex
            # matches -- NOT a mid-string substring. So a bare "visual" does NOT
            # skip Qwen3.5's vision tower, which lives at "model.visual.*"; the
            # explicit "model.visual" prefix is required. InternVL's tower is
            # top-level "vision_model.*" so "vision_model" works. Patterns that
            # don't match a given model are simply ignored. (Gemma's vision
            # module path must be verified and added here before its run.)
            # --quant-skip-modules overrides this default per model (e.g. Gemma
            # used model.vision_tower,model.embed_vision,lm_head on its branch).
            llm_int8_skip_modules=(skip_modules if skip_modules is not None
                                   else list(DEFAULT_VISION_SKIP_MODULES)),
        )
    elif dtype != "auto":
        kwargs["torch_dtype"] = dtype
    return kwargs


def _install_bnb_remote_model_compat() -> None:
    """Bridge older remote-code models to newer bitsandbytes quantizers."""
    try:
        from transformers import PreTrainedModel
    except ImportError:
        return
    if hasattr(PreTrainedModel, "all_tied_weights_keys"):
        return

    def _get_all_tied_weights_keys(self):
        keys = getattr(self, "_all_tied_weights_keys_compat", None)
        if keys is None:
            keys = getattr(self, "_tied_weights_keys", None)
        if keys is None:
            return {}
        if hasattr(keys, "keys"):
            return keys
        return {key: [] for key in keys}

    def _set_all_tied_weights_keys(self, value):
        self.__dict__["_all_tied_weights_keys_compat"] = value

    PreTrainedModel.all_tied_weights_keys = property(_get_all_tied_weights_keys, _set_all_tied_weights_keys)


def _load_with_backend(model_id: str, backend: str, dtype_name: str, trust_remote_code: bool, quantization: str,
                       skip_modules: list[str] | None = None) -> LoadedModel:
    from transformers import AutoProcessor, AutoTokenizer

    kwargs = _model_kwargs(dtype_name, trust_remote_code, quantization, skip_modules)
    if quantization == "4bit":
        _install_bnb_remote_model_compat()

    def _load_automl():
        from transformers import AutoModelForMultimodalLM
        model = AutoModelForMultimodalLM.from_pretrained(model_id, **kwargs)
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        return LoadedModel(model, processor=processor, backend="automl")

    def _load_image_text_to_text():
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        return LoadedModel(model, processor=processor, backend="image_text_to_text")

    def _load_llava_onevision():
        from transformers import LlavaOnevisionForConditionalGeneration
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(model_id, **kwargs)
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        try:
            processor.tokenizer.padding_side = "left"
        except Exception:
            pass
        return LoadedModel(model, processor=processor, backend="llava_onevision")

    def _load_auto_model():
        from transformers import AutoModel
        model = AutoModel.from_pretrained(model_id, **kwargs)
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        return LoadedModel(model, processor=processor, backend="auto_model")

    def _load_internvl_chat():
        from transformers import AutoModel
        internvl_kwargs = dict(kwargs)
        # InternVL3.5-38B keeps its large InternViT-6B vision tower in bf16
        # (not 4bit; see _model_kwargs), which pushes the footprint to ~30GB.
        # device_map="auto" reserves headroom and then offloads to CPU, which
        # bnb 4bit rejects. Give accelerate (almost) the whole 32GB GPU so the
        # whole model stays on-device. Env override MLLM_GPU_MAX_MEMORY (e.g.
        # "31GiB") for other GPUs; only applied when a quantized config is set.
        if internvl_kwargs.get("quantization_config") is not None:
            import os
            internvl_kwargs["max_memory"] = {0: os.environ.get("MLLM_GPU_MAX_MEMORY", "31GiB")}
        model = AutoModel.from_pretrained(model_id, **internvl_kwargs)
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code, use_fast=False)
        model.eval()
        return LoadedModel(model, tokenizer=tokenizer, backend="internvl_chat")

    def _load_minicpm_chat():
        from transformers import AutoModel
        model = AutoModel.from_pretrained(model_id, **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        model.eval()
        return LoadedModel(model, tokenizer=tokenizer, backend="minicpm_chat")

    loaders = {
        "automl": _load_automl,
        "image_text_to_text": _load_image_text_to_text,
        "llava_onevision": _load_llava_onevision,
        "auto_model": _load_auto_model,
        "internvl_chat": _load_internvl_chat,
        "minicpm_chat": _load_minicpm_chat,
    }
    if backend != "auto":
        loaded = loaders[backend]()
        loaded.model.eval()
        return loaded

    errors = []
    for name in ("automl", "image_text_to_text", "llava_onevision", "auto_model"):
        try:
            loaded = loaders[name]()
            loaded.model.eval()
            return loaded
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("failed to load model with auto backend: " + " | ".join(errors))


def _device(model) -> Any:
    if hasattr(model, "device"):
        return model.device
    try:
        return next(model.parameters()).device
    except StopIteration:
        return "cuda"


def _chat_template(processor, messages):
    try:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if isinstance(text, str) and text.endswith("<think>\n"):
            text = text[:-len("<think>\n")] + "<think>\n\n</think>\n\n"
        return text


def _standard_generate(loaded: LoadedModel, image: Image.Image, prompt: str, args) -> str:
    import torch

    processor = loaded.processor
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = _chat_template(processor, messages)
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True).to(_device(loaded.model))

    gen_kwargs = {"max_new_tokens": args.max_new_tokens, "do_sample": args.temperature > 0}
    if args.temperature > 0:
        gen_kwargs["temperature"] = args.temperature
        gen_kwargs["top_p"] = args.top_p
    with torch.no_grad():
        output_ids = loaded.model.generate(**inputs, **gen_kwargs)
    prompt_len = inputs["input_ids"].shape[-1] if isinstance(inputs, dict) else inputs.input_ids.shape[-1]
    generated_ids = output_ids[0][prompt_len:]
    return processor.decode(generated_ids, skip_special_tokens=True).strip()


def _internvl_pixel_values(loaded: LoadedModel, image: Image.Image, args):
    import torch
    from torchvision import transforms
    from torchvision.transforms.functional import InterpolationMode

    image_size = getattr(getattr(loaded.model.config, "vision_config", None), "image_size", 448)
    image_size = getattr(loaded.model.config, "force_image_size", None) or image_size
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    dtype = torch.bfloat16 if args.torch_dtype in {"auto", "bf16", "bfloat16"} else torch.float16
    return transform(image).unsqueeze(0).to(device=_device(loaded.model), dtype=dtype)


def _internvl_chat_generate(loaded: LoadedModel, image: Image.Image, prompt: str, args) -> str:
    pixel_values = _internvl_pixel_values(loaded, image, args)
    generation_config = {"max_new_tokens": args.max_new_tokens, "do_sample": args.temperature > 0}
    if args.temperature > 0:
        generation_config.update({"temperature": args.temperature, "top_p": args.top_p})
    return str(loaded.model.chat(loaded.tokenizer, pixel_values, prompt, generation_config))


def _minicpm_chat_generate(loaded: LoadedModel, image: Image.Image, prompt: str, args) -> str:
    msgs = [{"role": "user", "content": prompt}]
    # MiniCPM remote-code APIs have varied slightly across releases. Try the
    # common signatures without hiding the final error if none match.
    gen_kwargs = {"max_new_tokens": args.max_new_tokens}
    if args.temperature > 0:
        gen_kwargs.update({"temperature": args.temperature, "top_p": args.top_p, "do_sample": True})
    else:
        gen_kwargs.update({"do_sample": False})
    try:
        return str(loaded.model.chat(image=image, msgs=msgs, tokenizer=loaded.tokenizer, **gen_kwargs))
    except TypeError:
        return str(loaded.model.chat(image, msgs, loaded.tokenizer, **gen_kwargs))


def generate_raw(loaded: LoadedModel, image: Image.Image, prompt: str, args) -> str:
    if loaded.backend == "internvl_chat":
        return _internvl_chat_generate(loaded, image, prompt, args)
    if loaded.backend == "minicpm_chat":
        return _minicpm_chat_generate(loaded, image, prompt, args)
    return _standard_generate(loaded, image, prompt, args)


def run_one(loaded: LoadedModel, image_path: Path, prompt: str, args) -> dict[str, Any]:
    image = Image.open(image_path).convert("RGB")
    last_error = ""
    raw_text = ""
    for attempt in range(args.max_retries + 1):
        user_prompt = prompt
        if attempt > 0:
            user_prompt += (
                f"\nPrevious output failed validation: {last_error}\n"
                "Fix JSON only. Return exactly this schema and no extra keys:\n"
                '{"total_mass_g":0.0,"total_energy_kcal":0.0}\n'
            )
        raw_text = generate_raw(loaded, image, user_prompt, args).strip()
        json_str = extract_json_object(raw_text)
        if json_str is None:
            last_error = "no JSON object found"
            continue
        try:
            parsed = json.loads(json_str)
            if not isinstance(parsed, dict):
                raise ValueError(f"top-level JSON must be object, got {type(parsed).__name__}")
            return {
                "raw_text": raw_text,
                "validated": validate_estimate(parsed),
                "attempts": attempt + 1,
                "error": None,
            }
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            last_error = str(exc).splitlines()[0]
    return {"raw_text": raw_text, "validated": None, "attempts": args.max_retries + 1, "error": last_error}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run a Hugging Face MLLM baseline.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument(
        "--backend",
        choices=("auto", "automl", "image_text_to_text", "llava_onevision", "auto_model", "internvl_chat", "minicpm_chat"),
        default="auto",
    )
    p.add_argument("--model-family", default="UNKNOWN_FAMILY")
    p.add_argument("--model-scale", default="UNKNOWN_SCALE")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--torch-dtype", choices=("auto", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"), default="bf16")
    p.add_argument("--quantization", choices=("4bit", "none"), default="4bit")
    p.add_argument(
        "--quant-skip-modules",
        default=None,
        help="Comma-separated module-name prefixes kept OUT of 4bit (overrides the "
        "built-in vision default). transformers matches at the START of a module's "
        "full name (or endswith/regex). E.g. Gemma: "
        "'model.vision_tower,model.embed_vision,lm_head'.",
    )
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--limit-per-prior",
        type=int,
        default=None,
        help="Keep at most this many rows for each prior after optional ordering.",
    )
    p.add_argument(
        "--order-by-prior",
        action="store_true",
        help="Run rows grouped by prior, preserving manifest order within each prior.",
    )
    return p.parse_args()


def _select_rows(rows: list[dict], args) -> list[dict]:
    if args.order_by_prior:
        grouped: dict[str, list[dict]] = defaultdict(list)
        prior_order: list[str] = []
        for row in rows:
            prior = str(row.get("prior"))
            if prior not in grouped:
                prior_order.append(prior)
            grouped[prior].append(row)
        rows = [row for prior in prior_order for row in grouped[prior]]
    if args.limit_per_prior is not None:
        kept = []
        counts: dict[str, int] = defaultdict(int)
        for row in rows:
            prior = str(row.get("prior"))
            if counts[prior] >= args.limit_per_prior:
                continue
            kept.append(row)
            counts[prior] += 1
        rows = kept
    if args.limit is not None:
        rows = rows[:args.limit]
    return rows


def main() -> int:
    args = parse_args()
    rows = _select_rows(read_jsonl(args.manifest), args)

    skip_modules = (
        [s.strip() for s in args.quant_skip_modules.split(",") if s.strip()]
        if args.quant_skip_modules is not None else None
    )
    loaded = _load_with_backend(args.model_id, args.backend, args.torch_dtype, args.trust_remote_code, args.quantization, skip_modules)
    out_rows = []
    for i, row in enumerate(rows, start=1):
        result = run_one(loaded, Path(row["image_path"]), str(row["prompt"]), args)
        validated = result["validated"] or {}
        out_rows.append(
            {
                "sample_id": row["sample_id"],
                "prior": row["prior"],
                "model_id": args.model_id,
                "model_family": args.model_family,
                "model_scale": args.model_scale,
                "backend": loaded.backend,
                "requested_backend": args.backend,
                "quantization": args.quantization,
                "torch_dtype": args.torch_dtype,
                "raw_text": result["raw_text"],
                "parse_ok": result["validated"] is not None,
                "parse_error": result["error"],
                "attempts": result["attempts"],
                "estimated_mass_g": validated.get("total_mass_g"),
                "estimated_kcal": validated.get("total_energy_kcal"),
            }
        )
        print({"row": i, "n": len(rows), "sample_id": row["sample_id"], "prior": row["prior"], "ok": result["validated"] is not None})
    write_jsonl(args.out, out_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
