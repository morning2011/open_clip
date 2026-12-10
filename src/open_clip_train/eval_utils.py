"""Evaluation mechanics shared by modality-specific runners and trainer entrypoints."""
import json
import os
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from tqdm import tqdm

from open_clip import get_input_dtype
from open_clip_train.precision import get_autocast


def accuracy(output, target, topk=(1,)):
    pred = output.topk(max(topk), 1, True, True)[1].t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    return [correct[:k].reshape(-1).float().sum().item() for k in topk]


def iter_eval_batches(dataloader, device, rank=0, use_fsdp_eval=False, unit_scale=None):
    """Let rank zero drive exhaustion while every FSDP rank performs the same number of forwards."""
    if not use_fsdp_eval:
        yield from (tqdm(dataloader, unit_scale=unit_scale) if unit_scale is not None else dataloader)
        return
    signal = torch.zeros(1, device=device, dtype=torch.long)
    iterator = iter(dataloader) if rank == 0 else None
    while True:
        batch = next(iterator, None) if rank == 0 else None
        if rank == 0:
            signal.fill_(batch is not None)
        dist.broadcast(signal, src=0)
        if signal.item() == 0:
            return
        yield batch


def run_classification_eval(
        model, classifier, dataloader, args, *, input_key, prepare_batch, create_dummy, use_fsdp_eval=False,
):
    device = torch.device(args.device)
    input_dtype = get_input_dtype(args.precision)
    autocast = get_autocast(args.precision, device_type=device.type, fsdp=getattr(args, 'fsdp', False))
    score = not use_fsdp_eval or args.rank == 0
    dummy = create_dummy(device, input_dtype) if not score else None
    top1, top5, n = 0., 0., 0
    with torch.inference_mode():
        for batch in iter_eval_batches(dataloader, device, args.rank, use_fsdp_eval, args.batch_size):
            if score:
                inputs, target = prepare_batch(batch, device, input_dtype)
            else:
                inputs = dummy
            with autocast():
                output = model(**{input_key: inputs})
                features = output[f'{input_key}_features'] if isinstance(output, dict) else output[0]
                if score:
                    logits = 100. * features @ classifier
            if score:
                acc1, acc5 = accuracy(logits, target, topk=(1, min(5, classifier.shape[1])))
                top1 += acc1
                top5 += acc5
                n += features.shape[0]
    return (top1 / n, top5 / n) if n else (0., 0.)


# Caption target/logit alignment conventions for validation CE.
#
# ``CAPTION_SHIFT_AR`` is the historical CoCa / MaMMUT text-tower contract: the
# returned ``logits`` cover the full caption row and ``logits[:, :-1]`` predict
# ``texts[:, 1:]`` (the SOT/BOS at ``texts[:, 0]`` is the conditioning start; the first
# predicted caption word is ``texts[:, 1]``).
#
# ``CAPTION_ALIGNED_PREFIX`` is the prefix-LM contract (GenLIP / GenLAP-style unified
# ``[prefix ; caption]`` sequences): the scored logits window is already aligned to the
# caption rows, ``logits[:, j]`` predicting ``texts[:, j]``, so every valid caption
# token -- including the first one (the BOS/start token) -- is a target.
CAPTION_SHIFT_AR = "shift"
CAPTION_ALIGNED_PREFIX = "prefix"

_PREFIX_ALIGNMENT_VALUES = {
    "prefix", "aligned", "no_shift", "prefix_lm", "prefix-lm", "prefixlm",
    "genlip", "genlap",
}
_SHIFT_ALIGNMENT_VALUES = {"shift", "ar", "ar_shift", "ar-shift", "coca", "shifted", "standard"}


def _unwrap_eval_model(model):
    """See ``open_clip.task.unwrap_model``; kept local so this module stays import-light."""
    seen = set()
    cur = model
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        inner = getattr(cur, "module", None)
        if inner is None:
            inner = getattr(cur, "_orig_mod", None)
        if inner is None:
            break
        cur = inner
    return cur


def _alignment_from_value(value) -> Optional[str]:
    if isinstance(value, bool):
        # True means the usual AR shift is applied; False means an already-aligned window.
        return CAPTION_SHIFT_AR if value else CAPTION_ALIGNED_PREFIX
    if isinstance(value, str):
        normalized = value.strip().lower().replace(" ", "_")
        if normalized in _SHIFT_ALIGNMENT_VALUES:
            return CAPTION_SHIFT_AR
        if normalized in _PREFIX_ALIGNMENT_VALUES:
            return CAPTION_ALIGNED_PREFIX
    return None


def resolve_caption_alignment(model=None, model_out=None, batch=None) -> str:
    """Resolve which target alignment a validation caption batch uses.

    Resolution order: explicit declarations on the batch dict / model output dict
    (``caption_alignment`` / ``caption_shift``), attributes on the (possibly wrapped)
    model, the model family traits (GenLIP/GenLAP are prefix-LM), a prefix-model class
    name heuristic, and finally the full-sequence ``image_seq_len`` marker. The default
    is :data:`CAPTION_SHIFT_AR`, preserving the long-standing CoCa/legacy contract and
    the existing scalar helper's behavior.
    """
    for source in (batch, model_out):
        if isinstance(source, dict):
            for key in ("caption_alignment", "caption_shift_mode", "text_alignment"):
                if key in source:
                    resolved = _alignment_from_value(source[key])
                    if resolved is not None:
                        return resolved
            if "caption_shift" in source:
                resolved = _alignment_from_value(source["caption_shift"])
                if resolved is not None:
                    return resolved

    unwrapped = _unwrap_eval_model(model) if model is not None else None
    if unwrapped is not None:
        for attr in ("caption_alignment", "caption_shift_mode", "text_alignment", "alignment"):
            value = getattr(unwrapped, attr, None)
            if value is not None:
                resolved = _alignment_from_value(value)
                if resolved is not None:
                    return resolved
        for attr in ("caption_shift", "shift_caption_labels", "uses_ar_shift"):
            value = getattr(unwrapped, attr, None)
            if isinstance(value, bool):
                return CAPTION_SHIFT_AR if value else CAPTION_ALIGNED_PREFIX
        if getattr(unwrapped, "prefix_caption_loss", False) or getattr(unwrapped, "prefix_lm", False):
            return CAPTION_ALIGNED_PREFIX
        try:
            from open_clip.model_traits import get_model_traits

            family = getattr(get_model_traits(unwrapped), "family", None)
            family_name = getattr(family, "value", family)
            if str(family_name).lower() in ("genlip", "genlap"):
                return CAPTION_ALIGNED_PREFIX
        except Exception:
            # Plain test doubles / models without ModelTraits fall through to heuristics/default.
            pass
        class_name = type(unwrapped).__name__.lower()
        if "genlip" in class_name or "genlap" in class_name or "prefix" in class_name:
            return CAPTION_ALIGNED_PREFIX

    if isinstance(model_out, dict) and model_out.get("image_seq_len") is not None:
        return CAPTION_ALIGNED_PREFIX
    return CAPTION_SHIFT_AR


def caption_ce_token_stats(
        logits: torch.Tensor,
        texts: torch.Tensor,
        text_valid: Optional[torch.Tensor] = None,
        pad_id: int = 0,
        *,
        alignment: str = CAPTION_SHIFT_AR,
        prefix_len: Optional[int] = None,
        compute_dtype: Optional[torch.dtype] = torch.float32,
) -> tuple[float, int]:
    """Return ``(ce_sum, num_valid_targets)`` for one eval batch's next-token caption CE.

    ``ce_sum`` is a Python float holding the fp64 sum of the per-token fp32 cross
    entropies; ``num_valid_targets`` counts the scored target tokens. Keeping the sum in
    fp64 (after an fp32 CE reduction) makes the global token-weighted mean invariant to
    how samples are split into batches, down to fp64 summation order (far inside the
    1e-6 batch-partition tolerance).

    Logits are upcast to ``compute_dtype`` (default fp32) before the vocabulary reduction,
    so bf16/fp16 model outputs do not reduce the CE in low precision. A batch with no
    valid targets returns ``(0.0, 0)`` instead of letting ``cross_entropy`` produce NaN;
    callers skip such batches and they never affect the global result.
    """
    if logits is None or texts is None:
        return 0.0, 0

    if text_valid is not None and torch.is_tensor(text_valid):
        text_valid = text_valid.to(device=texts.device)

    if alignment == CAPTION_ALIGNED_PREFIX:
        pred_logits = logits
        labels = texts
        valid = text_valid.bool() if text_valid is not None else labels != int(pad_id)
        # Full concatenated [prefix ; caption] logits from a prefix-LM producer (GenLIP
        # ``forward(compute_loss=False)`` returns logits (B, Ni+Lt, V) and image_seq_len=Ni):
        # caption token texts[:, j] at sequence position Ni+j is predicted by the hidden
        # state at Ni-1+j, i.e. the window [Ni-1, Ni+Lt-1).
        if prefix_len is not None and pred_logits.shape[1] != labels.shape[1]:
            ni = int(prefix_len)
            pred_logits = pred_logits[:, ni - 1:-1]
    else:
        pred_logits = logits[:, :-1]
        labels = texts[:, 1:]
        valid = text_valid[:, 1:].bool() if text_valid is not None else labels != int(pad_id)

    valid = valid.to(device=labels.device)
    num_valid = int(valid.sum().item())
    if num_valid == 0:
        # Every target position is masked (e.g. a batch whose captions contain only the
        # BOS/start token under the shifted convention). cross_entropy would return NaN;
        # report zero contribution and let the accumulator ignore the batch.
        return 0.0, 0

    ce_logits = pred_logits.to(compute_dtype) if compute_dtype is not None else pred_logits
    masked_labels = labels.masked_fill(~valid, -100)
    per_token_ce = F.cross_entropy(
        ce_logits.permute(0, 2, 1),
        masked_labels,
        ignore_index=-100,
        reduction="none",
    )
    # Index the valid terms before summing so ignored positions (whose logits are still
    # reduced by the kernel) cannot contribute; fp64 accumulation fixes partition order.
    ce_sum = float(per_token_ce[valid].double().sum().item())
    return ce_sum, num_valid


class CaptionLossAccumulator:
    """Token-weighted caption CE accumulated across validation batches.

    The reported ``val_generative_loss`` is the mean CE over every valid target token in
    the validation set -- not a sample-count-weighted average of per-batch token means.
    Variable-length captions and arbitrary batch partitions therefore yield the same
    value as one whole-set mean. ``num_samples`` (captions) is accounted separately so
    the reported sample count and all other metrics are untouched.
    """

    def __init__(self):
        self.ce_sum = 0.0
        self.num_targets = 0
        self.num_samples = 0
        self.num_empty_batches = 0
        self.num_batches = 0

    def update(self, ce_sum: float, num_targets: int, batch_size: int) -> None:
        self.ce_sum += float(ce_sum)
        self.num_targets += int(num_targets)
        self.num_samples += int(batch_size)
        self.num_batches += 1
        if int(num_targets) == 0:
            self.num_empty_batches += 1

    @property
    def loss(self) -> float:
        if self.num_targets == 0:
            # No scored targets anywhere (e.g. every validation caption is start-only
            # under the shifted convention): report a finite zero rather than NaN.
            return 0.0
        return self.ce_sum / self.num_targets


def caption_logits_batch_stats(
        model_out,
        batch: dict,
        *,
        pad_id: int = 0,
        model=None,
        alignment: Optional[str] = None,
) -> Optional[tuple[float, int]]:
    """Logits-recompute contract: token-exact CE stats from ``model_out["logits"]``.

    This is the path used by paired CoCa / MaMMUT / CLIP-family evaluations (and their
    test doubles). Returns ``None`` when the output carries no ``logits`` or the batch
    has no ``text``.
    """
    if not isinstance(model_out, dict) or not isinstance(batch, dict):
        return None
    texts = batch.get("text")
    if "logits" not in model_out or texts is None:
        return None
    text_valid = batch.get("text_valid")
    if alignment is None:
        alignment = resolve_caption_alignment(model=model, model_out=model_out, batch=batch)
    return caption_ce_token_stats(
        model_out["logits"],
        texts,
        text_valid=text_valid,
        pad_id=pad_id,
        alignment=alignment,
        prefix_len=model_out.get("image_seq_len"),
    )


def caption_scalar_batch_stats(
        model_out,
        batch: dict,
        *,
        pad_id: int = 0,
) -> Optional[tuple[float, int]]:
    """Model-reduced scalar contract for generative-only tasks (GenLIP / GenLAP).

    The task/model returns a per-batch token mean as ``caption_loss_ce`` (preferred, the
    pure CE), ``caption_loss`` or ``loss``. It is multiplied by the batch's valid target
    count (``batch["text_valid"]``, else ``text != pad_id``) so it joins the same global
    token-weighted accumulation. Returns ``None`` when no caption scalar/text is present.
    """
    if not isinstance(model_out, dict) or not isinstance(batch, dict):
        return None
    texts = batch.get("text")
    scalar = model_out.get("caption_loss_ce", model_out.get("caption_loss", model_out.get("loss")))
    if scalar is None or texts is None:
        return None
    scalar_value = float(scalar.detach().float().item()) if torch.is_tensor(scalar) else float(scalar)
    text_valid = batch.get("text_valid")
    if text_valid is not None and torch.is_tensor(text_valid):
        num_targets = int(text_valid.sum().item())
    else:
        num_targets = int((texts != int(pad_id)).sum().item())
    if num_targets == 0:
        # Pre-reduced mean over an empty target set is undefined; skip the batch so it
        # neither yields NaN nor changes the other batches' accumulated result.
        return 0.0, 0
    # A genuinely non-finite model loss with real targets is propagated, not hidden.
    return scalar_value * num_targets, num_targets


def caption_batch_stats(
        model_out,
        batch: dict,
        *,
        pad_id: int = 0,
        model=None,
        alignment: Optional[str] = None,
) -> Optional[tuple[float, int]]:
    """Per-batch ``(ce_sum, num_valid_targets)`` for either caption output contract.

    Tries the logits-recompute path first, then the model-reduced scalar path. Eval
    loops that know whether their task is paired should call the matching primitive
    (:func:`caption_logits_batch_stats` / :func:`caption_scalar_batch_stats`) to keep
    the historical branch semantics.
    """
    stats = caption_logits_batch_stats(
        model_out, batch, pad_id=pad_id, model=model, alignment=alignment)
    if stats is not None:
        return stats
    return caption_scalar_batch_stats(model_out, batch, pad_id=pad_id)


def maybe_compute_generative_loss(model_out, texts=None, text_valid=None, pad_id=0, shift=True):
    """Next-token validation CE as a per-batch mean (legacy scalar contract).

    ``shift=True`` (default) keeps the historical CoCa AR alignment
    (``logits[:, :-1]`` vs ``texts[:, 1:]``) and explicit ``text_valid[:, 1:]``
    precedence over the padding-id derivation. Pass ``shift=False`` for a prefix-aligned
    logits window whose first caption token is a target.

    New evaluation loops should use :func:`caption_batch_stats` with
    :class:`CaptionLossAccumulator` so variable-length captions are weighted by valid
    target tokens and arbitrary batching reproduces the whole-set mean. This wrapper is
    retained for direct callers and the legacy trainer shim.
    """
    if not isinstance(model_out, dict) or "logits" not in model_out or texts is None:
        return None
    alignment = CAPTION_SHIFT_AR if shift else CAPTION_ALIGNED_PREFIX
    ce_sum, num_valid = caption_ce_token_stats(
        model_out["logits"],
        texts,
        text_valid=text_valid,
        pad_id=pad_id,
        alignment=alignment,
        prefix_len=model_out.get("image_seq_len"),
    )
    if num_valid == 0:
        # The raw cross_entropy(ignore_index=-100) call would return NaN for an
        # all-ignored batch; the token accumulator skips such batches instead.
        return torch.zeros((), dtype=torch.float32)
    return torch.tensor(ce_sum / num_valid, dtype=torch.float32)


def log_eval_metrics(metrics, data, epoch, args, logger, tb_writer=None, backend=None):
    logger.info(f'Eval Epoch: {epoch} ' + '\t'.join(f'{k}: {v:.4f}' for k, v in metrics.items()))
    log_data = {'val/' + name: val for name, val in metrics.items()}
    if args.save_logs:
        if tb_writer is not None:
            for name, val in log_data.items():
                tb_writer.add_scalar(name, val, epoch)
        with open(os.path.join(args.checkpoint_path, 'results.jsonl'), 'a+') as f:
            f.write(json.dumps(metrics) + '\n')
    if backend is not None:
        step = (data['train'].dataloader.num_batches // args.accum_freq) * epoch if 'train' in data else None
        log_data['epoch'] = epoch
        backend.log(log_data, step=step)
