"""Regression tests for batch-invariant caption validation loss.

Covers the two caption evaluation paths (the task-based ``open_clip_train.train.evaluate``
and the legacy ``open_clip_train.legacy_train.evaluate``):

* variable-length captions are averaged over valid *target tokens* (not caption count), so
  every partition reproduces the whole-set mean within 1e-6 relative;
* a batch with no valid target (captions containing only the BOS/start token under the AR
  shift) contributes zero instead of NaN and leaves other batches' results unchanged;
* prefix-LM-style aligned logits count the first caption token (including BOS);
* bf16 eval reduces the CE in fp32 and stays within 1e-3 relative of fp32;
* sample counts and the contrastive/retrieval branch are untouched.
"""
import math
import types
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from open_clip.task import CoCaTask
from open_clip_train import legacy_train, train as task_train
from open_clip_train.eval_utils import CaptionLossAccumulator, caption_ce_token_stats

VOCAB = 12
PAD_ID = 0
BOS_ID = 1
EOS_ID = 9

# Six captions of varying valid length, incl. one that is only the start token.
# Each row is (token ids, validity mask); the collator right-pads with PAD_ID.
CAPTIONS = [
    ([BOS_ID, 2, 3, 4, EOS_ID], [True, True, True, True, True]),
    ([BOS_ID, 5, 6, EOS_ID], [True, True, True, True]),
    ([BOS_ID, 7], [True, True]),
    ([BOS_ID], [True]),  # start-only: no shifted AR target
    ([BOS_ID, 8, 2, EOS_ID], [True, True, True, True]),
    ([BOS_ID, 3, EOS_ID], [True, True, True]),
]

PARTITIONS = {
    "whole": [[0, 1, 2, 3, 4, 5]],
    "singles": [[i] for i in range(6)],
    "even_odd": [[0, 2, 4], [1, 3, 5]],
    "three_three": [[0, 1, 2], [3, 4, 5]],
    "start_isolated": [[3], [0, 1, 2, 4, 5]],
}


def make_args(precision="fp32", caption_alignment=None):
    args = types.SimpleNamespace(
        device="cpu",
        precision=precision,
        rank=0,
        local_rank=0,
        world_size=1,
        distributed=False,
        val_frequency=1,
        epochs=1,
        zeroshot_frequency=0,
        model="tiny-caption-eval",
        distill=False,
        siglip=False,
        local_loss=False,
        gather_with_grad=False,
        torchcompile=False,
        save_logs=False,
        wandb=False,
        trackio=False,
        fsdp=False,
        val_retrieval_chunk_size=0,
        val_retrieval_precision="fp32",
        checkpoint_path="/tmp",
    )
    if caption_alignment is not None:
        args.caption_alignment = caption_alignment
    return args


def collate(indices):
    rows = [CAPTIONS[i] for i in indices]
    length = max(len(tokens) for tokens, _ in rows)
    batch_size = len(rows)
    text = torch.full((batch_size, length), PAD_ID, dtype=torch.long)
    valid = torch.zeros((batch_size, length), dtype=torch.bool)
    for r, (tokens, mask) in enumerate(rows):
        text[r, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        valid[r, : len(mask)] = torch.tensor(mask, dtype=torch.bool)
    return {
        "image": torch.zeros(batch_size, 3, 8, 8),
        "text": text,
        "text_valid": valid,
    }


def make_loader(partition):
    batches = [collate(indices) for indices in partition]
    loader = mock.MagicMock()
    loader.__iter__.return_value = iter(batches)
    loader.num_samples = len(CAPTIONS)
    return loader


class DeterministicCaptionModel(nn.Module):
    """Paired-feature fake whose caption logits are a fixed function of token ids.

    ``alignment='shift'`` reproduces the CoCa contract (logits[:, j] -> text[:, j+1]);
    ``alignment='prefix'`` returns a window already aligned to the caption rows.
    """

    pad_id = PAD_ID

    def __init__(self, alignment="shift", logits_dtype=torch.float32, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.table = nn.Parameter(torch.randn(VOCAB, VOCAB, generator=generator) * 1.5,
                                   requires_grad=False)
        self.alignment = alignment
        self.logits_dtype = logits_dtype

    def forward(self, image, text, text_valid=None, **kwargs):
        logits = self.table[text].to(self.logits_dtype)  # (B, L, V)
        batch_size = text.shape[0]
        return {
            "image_features": torch.zeros(batch_size, 4),
            "text_features": torch.zeros(batch_size, 4),
            "logit_scale": torch.tensor(1.0),
            "logits": logits,
        }


class PrefixCaptionModel(DeterministicCaptionModel):
    """Class-name marker exercises prefix auto-detection without an explicit attribute."""

    def __init__(self, **kwargs):
        super().__init__(alignment="prefix", **kwargs)


def oracle(alignment="shift", dtype=torch.float32):
    """Token-weighted whole-set reference computed from one collated batch."""
    batch = collate(list(range(len(CAPTIONS))))
    model = DeterministicCaptionModel(alignment=alignment, logits_dtype=dtype)
    with torch.no_grad():
        logits = model(batch["image"], batch["text"], batch["text_valid"])["logits"].float()
    text = batch["text"]
    valid = batch["text_valid"]
    if alignment == "shift":
        logits = logits[:, :-1]
        labels = text[:, 1:]
        valid = valid[:, 1:]
    else:
        labels = text
    labels = labels.masked_fill(~valid, -100)
    per_token = F.cross_entropy(logits.permute(0, 2, 1), labels, ignore_index=-100,
                                reduction="none")
    scored = labels != -100
    return per_token[scored].double().mean().item(), int(scored.sum().item())


def run_evaluate(trainer, partition, *, precision="fp32", alignment="shift", model_cls=None):
    dtype = torch.bfloat16 if precision == "amp_bf16" else torch.float32
    cls = model_cls or (PrefixCaptionModel if alignment == "prefix"
                        else DeterministicCaptionModel)
    model = cls(logits_dtype=dtype) if model_cls is None else model_cls(logits_dtype=dtype)
    data = {"val": types.SimpleNamespace(dataloader=make_loader(PARTITIONS[partition]))}
    args = make_args(precision)
    if trainer == "legacy":
        metrics = legacy_train.evaluate(model, data, 1, args)
    else:
        task = CoCaTask(model, rank=0, world_size=1)
        metrics = task_train.evaluate(task, data, 1, args)
    return metrics


@pytest.mark.parametrize("trainer", ["task", "legacy"])
@pytest.mark.parametrize("partition", list(PARTITIONS))
def test_caption_loss_partition_invariant_token_weighted(trainer, partition):
    reference, n_targets = oracle("shift")
    assert n_targets == sum(len(tokens) - 1 for tokens, _ in CAPTIONS)  # BOS excluded by shift
    metrics = run_evaluate(trainer, partition)
    loss = metrics["val_generative_loss"]
    assert math.isfinite(loss), f"{trainer}/{partition} produced non-finite loss {loss}"
    assert metrics["num_samples"] == len(CAPTIONS)
    assert abs(loss - reference) <= 1e-6 * max(1.0, abs(reference)), (
        f"{trainer}/{partition}: loss={loss!r} reference={reference!r}")


@pytest.mark.parametrize("trainer", ["task", "legacy"])
def test_empty_target_batch_does_not_poison_total(trainer):
    """The start-only row alone forms a batch with zero shifted targets -> no NaN."""
    reference, _ = oracle("shift")
    isolated = run_evaluate(trainer, "start_isolated")["val_generative_loss"]
    singles = run_evaluate(trainer, "singles")["val_generative_loss"]
    whole = run_evaluate(trainer, "whole")["val_generative_loss"]
    for value in (isolated, singles, whole):
        assert math.isfinite(value)
        assert abs(value - reference) <= 1e-6 * max(1.0, abs(reference))
    # The empty batch must not change the other batches' accumulated result.
    assert abs(isolated - whole) <= 1e-9


@pytest.mark.parametrize("trainer", ["task", "legacy"])
def test_prefix_style_first_caption_word_counted(trainer):
    reference, n_targets = oracle("prefix")
    assert n_targets == sum(len(tokens) for tokens, _ in CAPTIONS)  # every valid token incl. BOS
    for partition in ("whole", "singles", "start_isolated"):
        metrics = run_evaluate(trainer, partition, alignment="prefix")
        loss = metrics["val_generative_loss"]
        assert math.isfinite(loss)
        assert abs(loss - reference) <= 1e-6 * max(1.0, abs(reference)), (
            f"{trainer}/{partition} prefix: loss={loss!r} ref={reference!r}")


@pytest.mark.parametrize("trainer", ["task", "legacy"])
def test_bf16_caption_loss_matches_fp32_within_one_per_mille(trainer):
    fp32 = run_evaluate(trainer, "whole", precision="fp32")["val_generative_loss"]
    bf16 = run_evaluate(trainer, "whole", precision="amp_bf16")["val_generative_loss"]
    assert math.isfinite(bf16)
    relative = abs(bf16 - fp32) / max(abs(fp32), 1e-12)
    assert relative <= 1e-3, f"bf16={bf16} fp32={fp32} rel={relative}"


def test_accumulator_and_stats_empty_batch_safe():
    ce_sum, n_valid = caption_ce_token_stats(
        torch.zeros(1, 1, VOCAB), torch.tensor([[BOS_ID]]), pad_id=PAD_ID)
    assert (ce_sum, n_valid) == (0.0, 0)
    acc = CaptionLossAccumulator()
    acc.update(0.0, 0, 1)  # start-only batch
    assert acc.loss == 0.0 and acc.num_empty_batches == 1 and acc.num_samples == 1
    # A following real batch is unaffected.
    logits = torch.randn(2, 4, VOCAB)
    texts = torch.tensor([[BOS_ID, 2, 3, EOS_ID], [BOS_ID, 5, 6, EOS_ID]])
    batch_sum, batch_n = caption_ce_token_stats(logits, texts, pad_id=PAD_ID)
    acc.update(batch_sum, batch_n, 2)
    expected = batch_sum / batch_n
    assert math.isclose(acc.loss, expected, rel_tol=1e-12)
    assert acc.num_targets == batch_n and acc.num_samples == 3


class _ScalarGenTask:
    """Duck-typed generative-only task returning a pre-reduced caption CE scalar."""

    primary_key = "image"

    def __init__(self):
        generator = torch.Generator().manual_seed(3)
        self.table = torch.randn(VOCAB, VOCAB, generator=generator) * 1.0

    def eval(self):
        return self

    def prepare_batch(self, batch, device, input_dtype=None):
        return batch

    def batch_size(self, batch):
        return batch["text"].shape[0]

    def __call__(self, batch):
        text, valid = batch["text"], batch["text_valid"]
        logits = self.table[text]
        ce = F.cross_entropy(logits.reshape(-1, VOCAB), text.reshape(-1), reduction="none")
        ce = ce.reshape(text.shape)
        return {"caption_loss_ce": ce[valid].mean(), "loss": ce[valid].mean()}


def test_model_reduced_scalar_branch_is_token_weighted():
    task = _ScalarGenTask()
    batch = collate(list(range(len(CAPTIONS))))
    # The scalar contract is a per-batch token mean; the evaluator must combine batches
    # by valid token count, so partitions agree with the whole-set token mean.
    text, valid = batch["text"], batch["text_valid"]
    with torch.no_grad():
        ce = F.cross_entropy(task.table[text].reshape(-1, VOCAB), text.reshape(-1),
                             reduction="none").reshape(text.shape)
    oracle_loss = ce[valid].double().mean().item()
    results = {}
    for name, partition in PARTITIONS.items():
        loader = make_loader(partition)
        data = {"val": types.SimpleNamespace(dataloader=loader)}
        metrics = task_train.evaluate(_ScalarGenTask(), data, 1, make_args())
        results[name] = metrics["val_generative_loss"]
        assert metrics["num_samples"] == len(CAPTIONS)
    for name, value in results.items():
        assert math.isfinite(value), name
        assert abs(value - oracle_loss) <= 1e-6 * max(1.0, abs(oracle_loss)), (name, value, oracle_loss)
    assert abs(results["singles"] - results["whole"]) <= 1e-6


def test_contrastive_and_retrieval_metrics_remain_present():
    """The paired branch still reports clip loss + retrieval metrics + sample count."""
    metrics = run_evaluate("task", "whole")
    assert metrics["num_samples"] == len(CAPTIONS)
    assert math.isfinite(metrics["clip_val_loss"])
    assert "image_to_text_R@1" in metrics and "text_to_image_R@1" in metrics
    assert all(math.isfinite(metrics[k]) for k in
               ("image_to_text_R@1", "text_to_image_R@1", "image_to_text_mean_rank"))
