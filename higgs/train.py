"""Train one hierarchy stage on a frozen whole-graph split."""

import math
from pathlib import Path

import torch
from omegaconf import OmegaConf
from pytorch_lightning import Callback, Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from higgs.models import build_model, loaders, restore_model, state_hash
from higgs.project import new_run, read_json, require, sha256, write_json

MONITORS = {"h1": "val/h1_total", "h2": "val/beta_h2_loss", "glue": "val/epoch_NLL"}


class FiniteLoss(Callback):
    def __init__(self, monitor):
        self.monitor = monitor
        self.training_steps = 0
        self.validations = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        require(loss is not None and torch.isfinite(loss).all().item(), "Nonfinite training loss")
        self.training_steps += 1

    def on_validation_epoch_end(self, trainer, pl_module):
        value = float(trainer.callback_metrics[self.monitor].detach().cpu())
        require(math.isfinite(value), f"Nonfinite validation loss for {self.monitor}")
        self.validations.append({"epoch": trainer.current_epoch, "value": value})


def export(project, stage, checkpoint, target):
    """Write a portable PyTorch model alongside Lightning's local resume file."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload = {k: ck[k] for k in ("epoch", "global_step", "optimizer_states", "lr_schedulers")}
    payload.update(
        format_version=1,
        dataset=project.name,
        stage=stage,
        hierarchy_sha256=project.cfg.hierarchy_sha256,
        fusion=dict(project.cfg.fusion) if stage == "h1" else None,
        state_dict=dict(ck["state_dict"]),
    )
    require(
        all(bool(torch.isfinite(t).all()) for t in payload["state_dict"].values()),
        "Nonfinite checkpoint parameters",
    )
    torch.save(payload, target)
    restored = restore_model(project, stage, target)
    require(
        state_hash(restored.state_dict()) == state_hash(payload["state_dict"]),
        "Strict reload changed model tensors",
    )
    return {"epoch": int(ck["epoch"]), "step": int(ck["global_step"]), "sha256": sha256(target)}


def train(project, stage, device, output=None, smoke=False, resume=None):
    project.check_files("data")
    cfg = project.stage_config(stage, gpu=device == "gpu")
    epochs = 1 if smoke else cfg.train.n_epochs
    cfg.train.n_epochs = epochs
    cadence = 1 if smoke else cfg.general.check_val_every_n_epochs
    cfg.general.check_val_every_n_epochs = cadence
    require(epochs % cadence == 0, "Validation must include the final epoch")
    recipe = {
        "dataset": project.name,
        "stage": stage,
        "smoke": smoke,
        "hierarchy_sha256": project.cfg.hierarchy_sha256,
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    if resume:
        require(not output, "Choose either --resume or --output")
        out = Path(resume).resolve()
        last = out / "checkpoints" / "last.ckpt"
        require(
            last.is_file() and not (out / "summary.json").exists(),
            "Expected an interrupted training directory",
        )
        require(read_json(out / "recipe.json") == recipe, "Resume configuration mismatch")
    else:
        out = new_run(project.name, "train_" + stage, output)
        write_json(out / "recipe.json", recipe)
        last = None
    print(f"Training output {out}", flush=True)
    seed_everything(int(cfg.train.seed), workers=True)
    if project.name == "sbm":
        torch.set_num_threads(1)
    data = loaders(project, stage)
    model = build_model(project, stage, cfg=cfg, training_loader=data["train"])
    initial = state_hash(model.state_dict()) if smoke else None
    monitor = MONITORS[stage]
    audit = FiniteLoss(monitor)
    save = ModelCheckpoint(
        dirpath=str(out / "checkpoints"),
        filename="epoch={epoch}",
        auto_insert_metric_name=False,
        monitor=monitor,
        save_top_k=2,
        save_last=True,
        mode="min",
        every_n_epochs=cadence,
    )
    batches = min(2, len(data["train"])) if smoke else len(data["train"])
    expected = epochs * batches
    if stage == "h1" and not smoke:
        require(
            expected == project.manifest["h1_training"]["h1_optimizer_steps"],
            "The number of H1 updates differs from the reference training budget",
        )
    # Exercise the singleton validation tail in IMDB-BINARY even in a short H1 test.
    short_val = smoke and not (project.name == "imdb_binary" and stage == "h1")
    trainer = Trainer(
        accelerator=device,
        devices=1,
        max_epochs=epochs,
        gradient_clip_val=cfg.train.clip_grad,
        check_val_every_n_epoch=cadence,
        val_check_interval=cfg.general.val_check_interval or 1.0,
        num_sanity_val_steps=0,
        limit_train_batches=batches if smoke else 1.0,
        limit_val_batches=min(2, len(data["val"])) if short_val else 1.0,
        limit_test_batches=0,
        callbacks=[audit, save],
        enable_progress_bar=bool(cfg.train.progress_bar) and not smoke,
        log_every_n_steps=1 if smoke else cfg.general.log_every_steps,
        default_root_dir=str(out),
        logger=CSVLogger(str(out), name="logs"),
    )
    trainer.fit(model, data["train"], data["val"], ckpt_path=str(last) if last else None)
    require(
        trainer.global_step == expected and trainer.current_epoch == epochs,
        "Incomplete training budget",
    )
    if smoke and not resume:
        require(
            audit.training_steps == batches and state_hash(model.state_dict()) != initial,
            "Short training did not update the model",
        )
    best = Path(save.best_model_path)
    require(
        best.is_file() and best.parent == out / "checkpoints", "Missing validation-selected weights"
    )
    info = export(project, stage, best, out / f"{stage}.pt")
    summary = {
        "dataset": project.name,
        "stage": stage,
        "smoke": smoke,
        "epochs": epochs,
        "global_step": trainer.global_step,
        "validation": audit.validations,
        "monitor": monitor,
        "best": info,
        "best_score": float(save.best_model_score),
        "last": "checkpoints/last.ckpt",
    }
    write_json(out / "summary.json", summary)
    print(f"Selected {out / (stage+'.pt')} at epoch {info['epoch']}", flush=True)
    return summary
