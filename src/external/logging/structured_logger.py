"""Channel 1 color-coded structured terminal logger and plain-text file archiver."""

from __future__ import annotations

from pathlib import Path
from typing import TextIO

from rich.console import Console

from src.domain.entities.observability import ExperimentSetupSummary, LogEvent, ProgressState

_CATEGORY_STYLES: dict[str, str] = {
    "SETUP": "bold cyan",
    "DATA": "bold bright_blue",
    "PREP": "cyan",
    "STRESSOR": "bold magenta",
    "FOLD": "white",
    "MODEL": "bold green",
    "HPO": "bold bright_cyan",
    "STAT": "blue",
    "PERSIST": "dim cyan",
    "WARN": "bold yellow",
    "FAIL": "bold red",
    "DONE": "bold bright_green",
}

_LEVEL_STYLES: dict[str, str] = {
    "INFO": "cyan",
    "STAGE": "bold blue",
    "SUCCESS": "bold green",
    "WARNING": "bold yellow",
    "ERROR": "bold red",
}


def _short_time(timestamp_iso: str) -> str:
    if "T" in timestamp_iso:
        tail = timestamp_iso.split("T", 1)[1]
        return tail[:8]
    return timestamp_iso[:8]


class StructuredTerminalLogger:
    """Writes color-coded process logs to Terminal 1 and plain-text logs to disk."""

    def __init__(
        self,
        *,
        log_file_path: str | Path | None = None,
        console: Console | None = None,
    ) -> None:
        self.console = console if console is not None else Console(highlight=False)
        self.log_file_path = Path(log_file_path) if log_file_path is not None else None
        self._file_handle: TextIO | None = None
        if self.log_file_path is not None:
            self.log_file_path.parent.mkdir(parents=True, exist_ok=True)
            self._file_handle = self.log_file_path.open("a", encoding="utf-8")

    def write_setup_banner(self, setup: ExperimentSetupSummary, total_units: int) -> None:
        """Emit consolidated runtime setup summary so users never need to hunt config files."""
        amp_tag = "AMP=on" if setup.amp_enabled else "AMP=off"
        vram_tag = f", VRAM<={setup.vram_limit_gb}GB" if setup.vram_limit_gb else ""
        gpu_name = setup.hardware_details.get("gpu_name")
        gpu_label = f" | gpu={gpu_name}" if gpu_name else ""
        cap_tag = f" (max_samples={setup.max_samples})" if setup.max_samples else ""
        highlights = "; ".join(setup.scenario_highlights) if setup.scenario_highlights else "standard"
        model_desc = ", ".join(
            f"{name}[{setup.model_devices.get(name, 'cpu')}]" for name in setup.model_names
        )

        lines = [
            f"Run ID    : {setup.run_id} | Mode: {setup.mode} | Preset: {setup.preset_name or 'custom'}",
            f"Scenario  : {setup.rq_id} ({setup.scenario_name}) — {highlights}",
            f"Data Pool : {setup.data_pool_name} | Datasets={setup.total_datasets}{cap_tag}",
            (
                f"Protocol  : {setup.n_splits}-fold CV | Scaler={setup.scaler} (train-only) | "
                f"nu={setup.calibration_nu} | Seeds={list(setup.stochastic_seeds)}"
            ),
            (
                f"Hardware  : {setup.hardware_profile_name} (deep={setup.hardware_device}{gpu_label}, "
                f"batch<={setup.max_deep_batch_size}, {amp_tag}{vram_tag})"
            ),
            f"Models    : {model_desc}",
            (
                f"Targets   : units={total_units} | out={setup.output_dir}"
                + (f" | log={setup.log_path}" if setup.log_path else "")
            ),
        ]

        self.console.rule("[bold cyan]SFF-OD Resolved Experiment Setup[/bold cyan]", style="cyan")
        for line in lines:
            label, value = line.split(":", 1)
            self.console.print(f"[bold white]{label}:[/bold white][bright_white]{value}[/bright_white]")
        self.console.rule(style="cyan")

        self._write_plain_line("=" * 72)
        self._write_plain_line("SFF-OD RESOLVED EXPERIMENT SETUP")
        for line in lines:
            self._write_plain_line(line)
        self._write_plain_line("=" * 72)

    def log_event(self, event: LogEvent) -> None:
        """Render a single structured LogEvent to stdout and plain-text log file."""
        ts = _short_time(event.timestamp_iso)
        cat_style = _CATEGORY_STYLES.get(event.category, _LEVEL_STYLES.get(event.level, "white"))
        ctx_tokens = [f"{k}={v}" for k, v in event.context.items()]
        ctx_plain = " | ".join(ctx_tokens)

        suffix = f" [dim]| {' '.join(ctx_tokens)}[/dim]" if ctx_tokens else ""
        self.console.print(
            f"[dim]{ts}[/dim] [{cat_style}][{event.category:<8}][/{cat_style}] "
            f"{event.message}{suffix}"
        )

        plain_line = f"{event.timestamp_iso} [{event.level}] [{event.category}] {event.message}"
        if ctx_plain:
            plain_line = f"{plain_line} | {ctx_plain}"
        self._write_plain_line(plain_line)

    def write_finish_banner(self, final_state: ProgressState) -> None:
        """Emit run completion summary with success percentage and error note if any."""
        c = final_state.counters
        status_style = "bold bright_green" if final_state.status == "COMPLETED" else "bold red"
        summary = (
            f"status={final_state.status} | elapsed={final_state.elapsed_sec:.2f}s | "
            f"units={c.completed_units}/{c.total_units} ({c.completion_pct:.1f}%) | "
            f"succeeded={c.succeeded_units} ({c.success_rate_pct:.1f}%) | "
            f"failed={c.failed_units} | skipped={c.skipped_units}"
        )
        self.console.rule(f"[{status_style}]Run Finished ({final_state.run_id})[/{status_style}]")
        self.console.print(f"[{status_style}]{summary}[/{status_style}]")
        if final_state.error_summary:
            self.console.print(f"[bold red]Last Error:[/bold red] {final_state.error_summary}")
        self.console.rule(style="dim")

        self._write_plain_line("-" * 72)
        self._write_plain_line(f"RUN FINISHED ({final_state.run_id}): {summary}")
        if final_state.error_summary:
            self._write_plain_line(f"LAST ERROR: {final_state.error_summary}")
        self._write_plain_line("-" * 72)

    def close(self) -> None:
        """Flush and close the backing log file if open."""
        if self._file_handle is not None:
            self._file_handle.flush()
            self._file_handle.close()
            self._file_handle = None

    def _write_plain_line(self, line: str) -> None:
        if self._file_handle is not None:
            self._file_handle.write(f"{line}\n")
            self._file_handle.flush()
