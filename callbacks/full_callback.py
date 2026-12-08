import os
import ignite.distributed as idist
import json
from ignite.engine import Engine, Events
import pprint
import collections
import time
import numpy as np
import torch
import io
import pickle
from pathlib import Path


class LoggingCallback:
    def __init__(self, cfg):
        self.cfg = cfg

    def start_logger(
        self,
    ):
        from environment_variables import CONFIG

        for key, value in CONFIG.items():
            os.environ.setdefault(key, value)  # values set by the job script win

        self.writer = None
        self.discord_hook = None
        if "discord" in self.cfg.logger_name and idist.get_rank() == 0:
            from train_utils.discord_hook import DiscordHook

            self.discord_hook = DiscordHook(
                title=self.cfg.name,
                project_name=self.cfg.project_name,
                discord_url=os.environ["DISCORD_URL"],
            )
        if "wandb" in self.cfg.logger_name and idist.get_rank() == 0:
            import wandb

            self.writer = wandb.init(
                project=self.cfg.project_name,
                id=self.cfg.get("wandb_run_id", self.cfg.name),
                config=json.loads(self.cfg.to_json_best_effort()),
                save_code=False,
                group=self.cfg.get("wandb_group", None),
                tags=list(self.cfg.get("wandb_tags", [])),
                name=self.cfg.name,
                resume="allow",
                allow_val_change=True,
            )
            # per-iteration values against global_step, everything else against epoch
            self.writer.define_metric("global_step")
            self.writer.define_metric("epoch")
            self.writer.define_metric("iter/*", step_metric="global_step")
            for prefix in ["train/*", "valid/*", "valid_test/*", "time/*", "gpu/*"]:
                self.writer.define_metric(prefix, step_metric="epoch")

    def _wandb_log(self, metrics, **step):
        """Logs flattened engine metrics in one call (dict values -> key_subkey)."""
        out = dict(step)
        for k, v in metrics.items():
            if "summary" in k:
                continue
            for k_i, v_i in (v.items() if type(v) == dict else [(None, v)]):
                if torch.is_tensor(v_i):
                    v_i = v_i.float().item()
                out[k if k_i is None else f"{k}_{k_i}"] = v_i
        self.writer.log(out)

    def on_train_epoch_end(self, trainer, optimizer):
        @trainer.on(Events.EPOCH_COMPLETED(every=1))
        def print_output(engine):
            if "wandb" in self.cfg.logger_name and idist.get_rank() == 0:
                self._wandb_log(engine.state.metrics, epoch=engine.state.epoch)
            if "discord" in self.cfg.logger_name and idist.get_rank() == 0:
                results = []
                for k, v in collections.OrderedDict(
                    sorted(engine.state.metrics.items())
                ).items():
                    if "summary" in k:
                        continue
                    if type(v) != dict:
                        results.append({"name": k, "value": v, "inline": True})
                self.discord_hook.send_message(
                    content=None,
                    description=f"Training Results for Epoch: {engine.state.epoch}",
                    results=results,
                    img=None,
                )


            if "text" in self.cfg.logger_name and idist.get_rank() == 0:
                print("TRAINER", engine.state.epoch)
                dict_res = {}
                for k, v in engine.state.metrics.items():
                    if "summary" in k:
                        continue
                    if type(v) == dict:
                        for k_i, v_i in v.items():
                            dict_res[f"{k}_{k_i}"] = v_i
                    else:
                        dict_res[f"{k}"] = v

                pprint.pprint(dict_res)

        @trainer.on(Events.EPOCH_COMPLETED(every=1))
        def print_lr(engine):
            for i, pg in enumerate(optimizer.param_groups):
                if "wandb" in self.cfg.logger_name and idist.get_rank() == 0:
                    self.writer.log(
                        {
                            f"train/lr_{i}": optimizer.param_groups[i]["lr"],
                            f"epoch": engine.state.epoch,
                        }
                    )
                if "text" in self.cfg.logger_name and idist.get_rank() == 0:
                    pprint.pprint({f"train/lr_{i}": optimizer.param_groups[i]["lr"]})

        # Training time and PyTorch's peak GPU memory per epoch (rank 0). These handlers
        # are registered before the validation run, so the time excludes validation.
        @trainer.on(Events.EPOCH_STARTED)
        def start_epoch_timer(engine):
            self._epoch_start = time.perf_counter()
            self._epoch_start_iter = engine.state.iteration
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

        @trainer.on(Events.EPOCH_COMPLETED(every=1))
        def log_epoch_time(engine):
            if idist.get_rank() != 0:
                return
            sec = time.perf_counter() - self._epoch_start
            steps = max(engine.state.iteration - self._epoch_start_iter, 1)
            stats = {
                "time/train_epoch_sec": sec,
                "time/train_sec_per_step": sec / steps,
                # cfg.bs is the global batch size (auto_dataloader splits it over the GPUs)
                "time/train_samples_per_sec": steps * self.cfg.bs / sec
                if "bs" in self.cfg else None,
                "time/job_elapsed_hours": (time.perf_counter() - self._run_start) / 3600,
            }
            if torch.cuda.is_available():
                gb = 1024**3
                stats["gpu/max_mem_allocated_gb"] = torch.cuda.max_memory_allocated() / gb
                stats["gpu/max_mem_reserved_gb"] = torch.cuda.max_memory_reserved() / gb
            stats = {k: v for k, v in stats.items() if v is not None}
            if "wandb" in self.cfg.logger_name:
                self.writer.log({**stats, "epoch": engine.state.epoch})
            if "text" in self.cfg.logger_name:
                pprint.pprint(stats)

        self._run_start = time.perf_counter()

    def on_train_iteration(self, trainer, model, scaler):
        @trainer.on(Events.ITERATION_COMPLETED(every=self.cfg.log_every))
        def print_iter_output(engine):
            if "wandb" in self.cfg.logger_name and idist.get_rank() == 0:
                self._wandb_log(
                    {f"iter/{k}": v for k, v in engine.state.output["losses"].items()},
                    global_step=engine.state.iteration,
                )
            if "text" in self.cfg.logger_name and idist.get_rank() == 0:
                pprint.pprint(
                    {
                        **engine.state.output["losses"],
                        f"global_step": engine.state.iteration,
                    }
                )

        @trainer.on(Events.ITERATION_COMPLETED(every=self.cfg.log_every))
        def log_gradients(engine):
            if idist.get_rank() == 0:
                batch_norm = []
                for param in model.parameters():
                    if param.requires_grad == True:
                        if param.grad is not None:
                            batch_norm.append(param.grad.float().cpu().numpy().max())
                gradients = np.mean(batch_norm)
            if (
                "wandb" in self.cfg.logger_name
                and idist.get_rank() == 0
                and scaler is not None
            ):
                self.writer.log(
                    {
                        f"iter/gradients": gradients,
                        f"iter/scaler": scaler.get_scale(),
                        f"global_step": engine.state.iteration,
                    }
                )
            elif "wandb" in self.cfg.logger_name and idist.get_rank() == 0:
                self.writer.log(
                    {
                        f"iter/gradients": gradients,
                        f"global_step": engine.state.iteration,
                    }
                )
            if (
                "text" in self.cfg.logger_name
                and idist.get_rank() == 0
                and scaler is not None
            ):
                pprint.pprint(
                    {
                        f"gradients": gradients,
                        f"scaler": scaler.get_scale(),
                        f"global_step": engine.state.iteration,
                    }
                )
            elif "text" in self.cfg.logger_name and idist.get_rank() == 0:
                pprint.pprint(
                    {
                        f"gradients": gradients,
                        f"global_step": engine.state.iteration,
                    }
                )

        if (
            "watch_grad" in self.cfg
            and self.cfg.watch_grad == True
            and self.writer is not None
        ):
            self.writer.watch(model, log_freq=500)

    def on_valid_epoch_end(self, trainer, evaluator):
        @evaluator.on(Events.EPOCH_STARTED)
        def start_eval_timer(engine):
            engine.state.eval_start_time = time.perf_counter()

        @evaluator.on(Events.EPOCH_COMPLETED(every=1))
        def print_eval_output(engine):
            # name the timing after the metric prefix: valid (every epoch) / valid_test (beam search)
            prefix = next((k.split("/")[0] for k in engine.state.metrics if "/" in k), "eval")
            eval_sec = {f"time/{prefix}_sec": time.perf_counter() - engine.state.eval_start_time}
            if "wandb" in self.cfg.logger_name and idist.get_rank() == 0:
                self._wandb_log({**engine.state.metrics, **eval_sec}, epoch=trainer.state.epoch)
            if "text" in self.cfg.logger_name and idist.get_rank() == 0:
                pprint.pprint(eval_sec)
            if "discord" in self.cfg.logger_name and idist.get_rank() == 0:
                results_train = []
                for k, v in collections.OrderedDict(
                    sorted(trainer.state.metrics.items())
                ).items():
                    if "summary" in k:
                        continue
                    if type(v) != dict:
                        results_train.append({"name": k, "value": v, "inline": True})

                results_valid = []
                for k, v in collections.OrderedDict(
                    sorted(engine.state.metrics.items())
                ).items():
                    if "summary" in k:
                        continue
                    if type(v) != dict:
                        results_valid.append({"name": k, "value": v, "inline": True})

                results = []
                for rt, rv in zip(results_train, results_valid):
                    name = rt["name"].replace("train_", "").replace("valid_", "")
                    rtv = "{:.4f}".format(round(rt["value"], 4))
                    rvv = "{:.4f}".format(round(rv["value"], 4))
                    results.append(
                        {
                            "name": name,
                            "value": f"{rtv} / {rvv}",
                            "inline": True,
                        }
                    )
                self.discord_hook.send_message(
                    content=None,
                    description=f"Results for Epoch: {trainer.state.epoch}",
                    results=results,
                    img=None,
                    color=16711680,
                )
            if "text" in self.cfg.logger_name and idist.get_rank() == 0:
                dict_res = {}
                for k, v in engine.state.metrics.items():
                    if "summary" in k:
                        continue
                    if type(v) == dict:
                        for k_i, v_i in v.items():
                            dict_res[f"{k}_{k_i}"] = v_i
                    else:
                        dict_res[f"{k}"] = v

                pprint.pprint({"epoch": trainer.state.epoch, **dict_res})


    def on_completion(self, trainer):
        @trainer.on(Events.COMPLETED)
        def finish_logging(engine):
            if "wandb" in self.cfg.logger_name and idist.get_rank() == 0:
                self.writer.finish()
