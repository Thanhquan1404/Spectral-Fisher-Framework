"""Channel 2 colorized, config-driven Rich TUI dashboard renderer.

Displays resolved setup, overall progress & success percentage, live execution cursor
with active model success loading bar, and stacked two-line SFF_OD vs. highest baseline
comparisons over configurable metrics from configs/external/dashboard.yaml.
"""

from __future__ import annotations

from rich import box
from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from src.domain.entities.observability import (
    LOWER_IS_BETTER_METRICS,
    DashboardConfig,
    DashboardThemeConfig,
    DatasetComparisonSummary,
    ModelMetricsSnapshot,
    ModelProgressSummary,
    ProgressState,
)
from src.external.dashboard.state_reader import DashboardSnapshotView

# Maps canonical metric keys to (column header, unit kind) for uniform formatting.
_METRIC_RENDER_SPECS: dict[str, tuple[str, str]] = {
    "aucpr": ("AUCPR", "pct"),
    "aucroc": ("AUCROC", "pct"),
    "accuracy": ("Acc", "pct"),
    "mcc": ("MCC", "ratio"),
    "f1": ("F1", "ratio"),
    "precision": ("Prec", "ratio"),
    "recall": ("Rec", "ratio"),
    "time_train": ("Fit(s)", "sec"),
    "time_test": ("Test(s)", "sec"),
    "time_total": ("Time", "sec"),
    "peak_memory_mb": ("RAM", "mb"),
    "memory_delta_mb": ("dRAM", "mb_delta"),
}


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "--:--:--"
    total = max(int(seconds), 0)
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d}"


def _format_metric_value(value: float | None, kind: str, *, score_as_percent: bool) -> str:
    if value is None:
        return "—"
    if kind == "pct":
        if score_as_percent:
            scaled = value * 100.0 if abs(value) <= 1.0 else value
            return f"{scaled:.1f}%"
        frac = value / 100.0 if abs(value) > 1.0 else value
        return f"{frac:.3f}"
    if kind == "ratio":
        return f"{value:.3f}"
    if kind == "sec":
        return f"{value:.2f}s" if value < 10.0 else f"{value:.1f}s"
    if kind == "mb":
        return f"{value:.0f}MB" if value >= 100.0 else f"{value:.1f}MB"
    if kind == "mb_delta":
        return f"{value:+.1f}MB"
    return f"{value:.3f}"


def _metric_comparison_style(
    metric_key: str,
    sff_val: float | None,
    base_val: float | None,
    accents: dict[str, str],
) -> str:
    if sff_val is None:
        return "dim"
    if base_val is None:
        return accents.get("sff_od_label", "bold bright_cyan")
    diff = sff_val - base_val
    if abs(diff) <= 1e-6:
        return accents.get("tie_metric", "turquoise2")
    sff_wins = (diff < 0.0) if metric_key in LOWER_IS_BETTER_METRICS else (diff > 0.0)
    return (
        accents.get("win_metric", "bold spring_green3")
        if sff_wins
        else accents.get("lose_metric", "bold orange_red1")
    )


def _select_visible_rows(
    rows: tuple[DatasetComparisonSummary, ...],
    max_shown: int | None,
) -> tuple[tuple[DatasetComparisonSummary, ...], bool]:
    if max_shown is None or len(rows) <= max_shown:
        return rows, False
    # Keep the latest entries, always ensuring any active dataset row remains visible.
    tail = list(rows[-max_shown:])
    if not any(r.is_current for r in tail):
        current_rows = [r for r in rows if r.is_current]
        if current_rows:
            tail = current_rows[:1] + list(rows[-(max_shown - 1) :])
    return tuple(tail), True


def _render_waiting_panel(view: DashboardSnapshotView, theme: DashboardThemeConfig) -> RenderableType:
    badge = theme.lifecycle_badges.get("WAITING", "bold gold1")
    border = theme.borders.get("waiting", "gold1")
    header_key = theme.accents.get("header_key", "bold turquoise2")

    hw_line = ""
    gpu_line = ""
    if getattr(view, "live_hardware", None) is not None and view.live_hardware is not None:
        hw = view.live_hardware
        temp_str = f"{hw.cpu_temperature_c:.1f}°C" if hw.cpu_temperature_c is not None else "N/A"
        t_color = (
            "bold orange_red1"
            if hw.thermal_status == "CRITICAL"
            else ("bold gold1" if hw.thermal_status == "WARM" else "bold spring_green3")
        )
        hw_line = (
            f"Live Hardware: RAM {hw.used_ram_gb:.1f}/{hw.total_ram_gb:.1f} GB ({hw.system_ram_percent:.1f}%) "
            f"| CPU Thermal: [{t_color}]{temp_str} [{hw.thermal_status}][/{t_color}] "
            f"| CPU Load: {hw.cpu_percent:.1f}%\n"
        )
        if hw.vram_total_mb is not None:
            v_pct = hw.vram_system_pct or 0.0
            v_color = "bold orange_red1" if v_pct >= 88.0 else ("bold gold1" if v_pct >= 75.0 else "bold spring_green3")
            g_temp_str = f"{hw.gpu_temperature_c:.1f}°C" if hw.gpu_temperature_c is not None else "N/A"
            gpu_line = (
                f"GPU Preservation: VRAM [{v_color}]{hw.vram_used_mb:.0f}/{hw.vram_total_mb:.0f} MB ({v_pct:.1f}%)[/{v_color}] "
                f"(90% Cap: {hw.vram_hard_cap_mb:.0f} MB | Headroom: {hw.vram_headroom_mb:.0f} MB) "
                f"| GPU Temp: {g_temp_str} [{hw.gpu_thermal_status}] "
                f"| Load: {hw.gpu_utilization_pct or 0.0:.0f}%\n"
            )

    body = Text.assemble(
        ("Status: ", "bold white"),
        ("WAITING FOR RUN\n", badge),
        ("Watching snapshot: ", "dim"),
        (f"{view.snapshot_location}\n", "bright_cyan"),
        (hw_line, "white") if hw_line else ("", ""),
        (gpu_line, "white") if gpu_line else ("", ""),
        (
            "Start an experiment or preview script in Terminal 1; "
            "this dashboard refreshes automatically.",
            "white",
        ),
    )
    return Panel(
        body,
        title=f"[{header_key}]SFF-OD Live Dashboard[/{header_key}]",
        border_style=border,
        padding=(1, 2),
    )


def _render_setup_panel(
    view: DashboardSnapshotView,
    state: ProgressState,
    theme: DashboardThemeConfig,
) -> Panel:
    setup = state.setup
    badge_style = theme.lifecycle_badges.get(view.lifecycle, "bold white")
    border_style = theme.borders.get("setup", "deep_sky_blue2")
    key_style = theme.accents.get("header_key", "bold turquoise2")

    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_column(style=key_style, width=12, no_wrap=True)
    grid.add_column(ratio=1)

    highlights = f" | [dim]{'; '.join(setup.scenario_highlights)}[/dim]" if setup.scenario_highlights else ""
    preset_txt = setup.preset_name or "custom"
    grid.add_row(
        "Scenario",
        f"[{key_style}]{setup.rq_id}[/{key_style}] ({setup.scenario_name})  "
        f"[dim]|[/dim] Mode: [bold white]{setup.mode}[/bold white]  "
        f"[dim]|[/dim] Preset: [medium_purple2]{preset_txt}[/medium_purple2]{highlights}",
    )

    cap_txt = f", max_samples={setup.max_samples}" if setup.max_samples else ""
    seeds_txt = ", ".join(str(s) for s in setup.stochastic_seeds)
    grid.add_row(
        "Data Setup",
        f"Pool: [bold deep_sky_blue1]{setup.data_pool_name}[/bold deep_sky_blue1] "
        f"({setup.total_datasets} active{cap_txt})  "
        f"[dim]|[/dim] Scaler: [{key_style}]{setup.scaler}[/{key_style}] (train-only)  "
        f"[dim]|[/dim] CV: {setup.n_splits}-fold  "
        f"[dim]|[/dim] nu={setup.calibration_nu}  "
        f"[dim]|[/dim] Seeds: [{seeds_txt}]",
    )

    amp_txt = "[spring_green3]AMP=on[/spring_green3]" if setup.amp_enabled else "[dim]AMP=off[/dim]"
    vram_txt = f" | VRAM<={setup.vram_limit_gb}GB" if setup.vram_limit_gb else ""
    device_color = (
        "spring_green3"
        if "cuda" in setup.hardware_device
        else ("medium_purple2" if setup.hardware_device == "mps" else "turquoise2")
    )
    grid.add_row(
        "Hardware",
        f"Profile: [{device_color}]{setup.hardware_profile_name}[/{device_color}] "
        f"(deep=[{device_color}]{setup.hardware_device}[/{device_color}], "
        f"batch<={setup.max_deep_batch_size}, {amp_txt}{vram_txt} | classical=[turquoise2]cpu[/turquoise2])",
    )

    roster_tokens: list[str] = []
    for name in setup.model_names:
        m_prog = state.model_progress.get(name)
        m_status = m_prog.status if m_prog else "PENDING"
        if m_status == "DONE":
            roster_tokens.append(f"[bold spring_green3]✓ {name}[/bold spring_green3]")
        elif m_status == "RUNNING":
            roster_tokens.append(f"[bold gold1]▶ {name}[/bold gold1]")
        elif m_status == "HAS_FAILURES":
            roster_tokens.append(f"[bold orange_red1]✗ {name}[/bold orange_red1]")
        else:
            roster_tokens.append(f"[dim]· {name}[/dim]")
    grid.add_row("Models", "  ".join(roster_tokens) if roster_tokens else "[dim]none[/dim]")

    title = (
        f"[{key_style}]SFF-OD MONITOR[/{key_style}]  "
        f"[{badge_style}] {view.lifecycle} [/{badge_style}]  "
        f"[dim]run_id={state.run_id}[/dim]"
    )
    return Panel(grid, title=title, border_style=border_style, padding=(0, 1))


def _render_progress_panel(
    view: DashboardSnapshotView,
    state: ProgressState,
    theme: DashboardThemeConfig,
) -> Panel:
    c = state.counters
    border_style = theme.borders.get("progress", "dodger_blue2")
    bar_style = theme.accents.get("progress_bar", "turquoise2")
    done_style = theme.accents.get("progress_bar_done", "spring_green3")

    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_column(style=f"bold {border_style}", width=12, no_wrap=True)
    grid.add_column(width=28)
    grid.add_column(ratio=1)

    completion_bar = ProgressBar(
        total=max(c.total_units, 1),
        completed=c.completed_units,
        complete_style=bar_style,
        finished_style=done_style,
        pulse_style=bar_style,
        width=26,
    )
    grid.add_row(
        "Completion",
        completion_bar,
        f"[bold {bar_style}]{c.completion_pct:5.1f}%[/bold {bar_style}] "
        f"([white]{c.completed_units}/{c.total_units} units[/white])",
    )

    win_style = theme.accents.get("win_metric", "bold spring_green3")
    warn_style = theme.accents.get("model_bar_warn", "gold1")
    lose_style = theme.accents.get("lose_metric", "bold orange_red1")
    success_style = (
        win_style if c.failed_units == 0 else (f"bold {warn_style}" if c.success_rate_pct >= 50.0 else lose_style)
    )
    success_bar = ProgressBar(
        total=max(c.completed_units, 1),
        completed=c.succeeded_units,
        complete_style=done_style if c.failed_units == 0 else warn_style,
        finished_style=done_style,
        width=26,
    )
    grid.add_row(
        "Success %",
        success_bar,
        f"[{success_style}]{c.success_rate_pct:5.1f}% succeeded[/{success_style}]  "
        f"([spring_green3]{c.succeeded_units} ok[/spring_green3] | "
        f"[orange_red1]{c.failed_units} failed[/orange_red1] | "
        f"[gold1]{c.skipped_units} skipped[/gold1] | "
        f"[dim]{c.remaining_units} left[/dim])",
    )

    hb_txt = (
        f"[bold {warn_style}]{view.heartbeat_age_sec:.1f}s (STALE)[/bold {warn_style}]"
        if view.lifecycle == "STALE" and view.heartbeat_age_sec is not None
        else (
            f"[spring_green3]{view.heartbeat_age_sec:.1f}s[/spring_green3]"
            if view.heartbeat_age_sec is not None
            else "[dim]--[/dim]"
        )
    )
    avg_txt = f"{state.avg_unit_sec:.2f}s/unit" if state.avg_unit_sec is not None else "--"
    grid.add_row(
        "Timing",
        f"Elapsed [bold white]{_format_duration(state.elapsed_sec)}[/bold white]",
        f"Avg: [white]{avg_txt}[/white]  [dim]|[/dim]  "
        f"ETA: [bold {bar_style}]{_format_duration(state.eta_sec)}[/bold {bar_style}]  [dim]|[/dim]  "
        f"Heartbeat: {hb_txt}",
    )

    return Panel(
        grid,
        title=f"[bold {border_style}]Overall Progress & Success Rate[/bold {border_style}]",
        border_style=border_style,
        padding=(0, 1),
    )


def _render_happening_now_panel(state: ProgressState, theme: DashboardThemeConfig) -> Panel:
    cur = state.cursor
    border_style = theme.borders.get("happening_now", "medium_purple2")
    ds_style = theme.accents.get("dataset_active", "bold deep_sky_blue1")
    model_style = theme.accents.get("model_active", "bold gold1")
    phase_style = theme.accents.get("phase_active", "bold spring_green3")

    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_column(style=f"bold {border_style}", width=15, no_wrap=True)
    grid.add_column(ratio=1)

    ds_txt = (
        f"[{ds_style}]{cur.dataset_name}[/{ds_style}] "
        f"({cur.dataset_index}/{cur.dataset_total}) — "
        f"N={cur.n_samples:,}, D={cur.n_features}, "
        f"outliers={cur.outlier_count:,} ({cur.outlier_ratio_pct:.2f}%)"
        if cur.dataset_name
        else "[dim]Waiting for dataset load...[/dim]"
    )
    grid.add_row("Dataset", ds_txt)

    model_prog: ModelProgressSummary | None = state.model_progress.get(cur.model_name)
    model_txt = (
        f"[{model_style}]{cur.model_name}[/{model_style}] "
        f"({cur.model_index}/{cur.model_total}) — "
        f"family=[white]{cur.model_family or 'unknown'}[/white], "
        f"device=[turquoise2]{cur.model_device}[/turquoise2]"
        if cur.model_name
        else "[dim]Waiting for model step...[/dim]"
    )
    grid.add_row("Active Model", model_txt)

    grid.add_row(
        "Step Context",
        f"Sweep=[{border_style}]{cur.sweep_label}[/{border_style}]  [dim]|[/dim]  "
        f"Fold=[white]{cur.fold_index}/{cur.fold_total}[/white]  [dim]|[/dim]  "
        f"Seed=[turquoise2]{cur.seed}[/turquoise2] ({cur.seed_index}/{cur.seed_total})  [dim]|[/dim]  "
        f"Phase=[{phase_style}]{cur.phase}[/{phase_style}] ({cur.step_elapsed_sec:.1f}s)",
    )

    bar_row = Table.grid(expand=True, padding=(0, 1))
    bar_row.add_column(width=28)
    bar_row.add_column(ratio=1)
    if model_prog is not None and model_prog.total_units > 0:
        ok_color = theme.accents.get("model_bar_ok", "spring_green3")
        warn_color = theme.accents.get("model_bar_warn", "gold1")
        model_bar = ProgressBar(
            total=model_prog.total_units,
            completed=model_prog.succeeded_units,
            complete_style=ok_color if model_prog.failed_units == 0 else warn_color,
            finished_style=ok_color,
            width=26,
        )
        rate_style = f"bold {ok_color}" if model_prog.failed_units == 0 else f"bold {warn_color}"
        bar_detail = (
            f"[{rate_style}]{model_prog.success_loading_pct:5.1f}% done-ok[/{rate_style}] "
            f"([spring_green3]{model_prog.succeeded_units}[/spring_green3]/{model_prog.total_units} units | "
            f"unit success: [{rate_style}]{model_prog.success_rate_pct:5.1f}%[/{rate_style}], "
            f"[orange_red1]{model_prog.failed_units} fail[/orange_red1])"
        )
    else:
        model_bar = ProgressBar(total=1, completed=0, width=26, complete_style="dim")
        bar_detail = "[dim]Waiting for active model units...[/dim]"

    bar_row.add_row(model_bar, bar_detail)
    grid.add_row("Model Loading", bar_row)

    return Panel(
        grid,
        title=f"[bold {border_style}]Happening Right Now[/bold {border_style}]",
        border_style=border_style,
        padding=(0, 1),
    )


def _metric_cells_for_row(
    metrics: ModelMetricsSnapshot | None,
    other: ModelMetricsSnapshot | None,
    *,
    visible_metrics: tuple[str, ...],
    score_as_percent: bool,
    accents: dict[str, str],
    highlight_against_other: bool,
) -> list[str]:
    cells: list[str] = []
    for key in visible_metrics:
        _, kind = _METRIC_RENDER_SPECS[key]
        val = metrics.get(key) if metrics else None
        formatted = _format_metric_value(val, kind, score_as_percent=score_as_percent)
        if val is None:
            cells.append("[dim]—[/dim]")
        elif highlight_against_other:
            other_val = other.get(key) if other else None
            style = _metric_comparison_style(key, val, other_val, accents)
            cells.append(f"[{style}]{formatted}[/{style}]")
        else:
            cells.append(f"[white]{formatted}[/white]")
    return cells


def _render_comparison_panel(state: ProgressState, config: DashboardConfig) -> Panel:
    comp_cfg = config.comparison_panel
    theme = config.theme
    border_style = theme.borders.get("comparison", "spring_green3")
    accents = theme.accents
    ds_style = accents.get("dataset_active", "bold deep_sky_blue1")
    sff_style = accents.get("sff_od_label", "bold bright_cyan")
    base_style = accents.get("baseline_label", "bold gold1")

    table = Table(
        expand=True,
        box=box.SIMPLE_HEAD,
        header_style="bold white",
        pad_edge=False,
        padding=(0, 1),
    )
    table.add_column("Dataset", min_width=12, no_wrap=True)
    table.add_column("Model", min_width=7, no_wrap=True)
    _kind_min_width = {"pct": 5, "ratio": 5, "sec": 5, "mb": 6, "mb_delta": 7}
    for key in comp_cfg.visible_metrics:
        header, kind = _METRIC_RENDER_SPECS[key]
        table.add_column(
            header,
            justify="right",
            min_width=max(len(header), _kind_min_width.get(kind, 5)),
            no_wrap=True,
        )

    visible_rows, truncated = _select_visible_rows(
        state.dataset_comparisons, comp_cfg.max_datasets_shown
    )
    if not visible_rows:
        table.add_row(
            "[dim]Waiting for scores...[/dim]",
            "—",
            *("—" for _ in comp_cfg.visible_metrics),
        )
    else:
        for idx, row in enumerate(visible_rows):
            prefix = "[bold gold1]▶[/bold gold1] " if row.is_current else "  "
            sweep_tag = f" [dim]({row.sweep_label})[/dim]" if row.sweep_label != "baseline" else ""
            ds_cell = f"{prefix}[{ds_style}]{row.dataset_name}[/{ds_style}]{sweep_tag}"

            sff_cells = _metric_cells_for_row(
                row.sff_od_metrics,
                row.best_baseline_metrics,
                visible_metrics=comp_cfg.visible_metrics,
                score_as_percent=comp_cfg.score_as_percent,
                accents=accents,
                highlight_against_other=True,
            )
            base_cells = _metric_cells_for_row(
                row.best_baseline_metrics,
                None,
                visible_metrics=comp_cfg.visible_metrics,
                score_as_percent=comp_cfg.score_as_percent,
                accents=accents,
                highlight_against_other=False,
            )

            base_label = (
                f"[{base_style}]{row.best_baseline_name}[/{base_style}]"
                if row.best_baseline_name
                else "[dim]pending[/dim]"
            )
            table.add_row(ds_cell, f"[{sff_style}]SFF_OD[/{sff_style}]", *sff_cells)
            table.add_row("", base_label, *base_cells)
            if idx < len(visible_rows) - 1:
                table.add_section()

    rank_header = _METRIC_RENDER_SPECS.get(comp_cfg.ranking_metric, (comp_cfg.ranking_metric.upper(), ""))[0]
    subtitle = (
        f"[dim]Showing latest {len(visible_rows)} of {len(state.dataset_comparisons)} datasets[/dim]"
        if truncated
        else None
    )
    return Panel(
        table,
        title=f"[bold {border_style}]{comp_cfg.title} (ranked by {rank_header})[/bold {border_style}]",
        subtitle=subtitle,
        border_style=border_style,
        padding=(0, 1),
    )


def _render_hardware_telemetry_panel(state: ProgressState, theme: DashboardThemeConfig) -> Panel:
    hw = state.hardware
    border_style = theme.borders.get("hardware", "turquoise2")

    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_column(style=f"bold {border_style}", width=15, no_wrap=True)
    grid.add_column(ratio=1)

    policy_color = (
        "turquoise2"
        if hw.policy_label in ("CRITICAL_MAX_2", "GPU_GOVERNED_90")
        else "spring_green3"
    )
    proc_txt = (
        f"[bold spring_green3]{hw.allocated_processors} Cores Active[/bold spring_green3]  "
        f"[dim]|[/dim] Policy: [{policy_color}]{hw.policy_label}[/{policy_color}] (Cap: {hw.max_allowed_processors} Cores)  "
        f"[dim]|[/dim] CPU Load: [white]{hw.cpu_percent:.1f}%[/white]"
    )
    grid.add_row("Processors", proc_txt)

    temp_txt = f"{hw.cpu_temperature_c:.1f}°C" if hw.cpu_temperature_c is not None else "N/A"
    if hw.thermal_status == "CRITICAL" or hw.is_throttled:
        th_badge = "[bold orange_red1]CRITICAL (>=90°C / THROTTLED)[/bold orange_red1]"
        temp_color = "bold orange_red1"
    elif hw.thermal_status == "WARM":
        th_badge = "[bold gold1]WARM (>=75°C)[/bold gold1]"
        temp_color = "bold gold1"
    else:
        th_badge = "[bold spring_green3]NORMAL (<75°C)[/bold spring_green3]"
        temp_color = "bold spring_green3"

    margin_txt = ""
    if hw.cpu_temperature_c is not None:
        margin = 90.0 - hw.cpu_temperature_c
        m_color = "bold orange_red1" if margin <= 3.0 else ("bold gold1" if margin <= 15.0 else "bold spring_green3")
        margin_txt = f"  [dim]|[/dim] Margin to 90°C: [{m_color}]{margin:+.1f}°C[/{m_color}]"

    thermal_txt = (
        f"Temp: [{temp_color}]{temp_txt}[/{temp_color}] — Status: {th_badge} "
        f"[bold bright_cyan][REALTIME][/bold bright_cyan]{margin_txt}  "
        f"[dim]|[/dim] Tripwire: [dim]>=90.0°C[/dim]"
    )
    grid.add_row("CPU Thermal", thermal_txt)

    mem_split_txt = (
        f"Data Loading: [bold deep_sky_blue1]{hw.data_loading_rss_mb:.1f} MB[/bold deep_sky_blue1] (array ingestion & scaling)  "
        f"[dim]|[/dim] Model Runtime: [bold medium_purple2]{hw.model_runtime_rss_mb:.1f} MB[/bold medium_purple2] (graph/trees & scoring)"
    )
    grid.add_row("Memory RSS", mem_split_txt)

    ram_style = (
        "bold orange_red1"
        if hw.is_memory_critical
        else ("bold gold1" if hw.system_ram_percent >= 80.0 else "bold spring_green3")
    )
    ram_bar = ProgressBar(
        total=100.0,
        completed=hw.system_ram_percent,
        complete_style=ram_style,
        finished_style=ram_style,
        width=26,
    )
    headroom_gb = max(0.0, (0.90 * hw.total_ram_gb) - hw.used_ram_gb)
    ram_detail = (
        f"[{ram_style}]{hw.used_ram_gb:.1f} GB / {hw.total_ram_gb:.1f} GB ({hw.system_ram_percent:.1f}%)[/{ram_style}]  "
        f"[dim]|[/dim] Safety Headroom: [{ram_style}]{headroom_gb:.1f} GB to 90% tripwire[/{ram_style}]"
    )
    ram_row = Table.grid(expand=True, padding=(0, 1))
    ram_row.add_column(width=28)
    ram_row.add_column(ratio=1)
    ram_row.add_row(ram_bar, ram_detail)
    grid.add_row("System RAM", ram_row)

    # GPU Preservation & Live Telemetry Panel Row (GTX 1660 / CUDA 90% Ceiling)
    if hw.vram_total_mb is not None:
        vram_pct = hw.vram_system_pct or 0.0
        vram_style = (
            "bold orange_red1"
            if vram_pct >= 88.0
            else ("bold gold1" if vram_pct >= 75.0 else "bold spring_green3")
        )
        vram_bar = ProgressBar(
            total=100.0,
            completed=vram_pct,
            complete_style=vram_style,
            finished_style=vram_style,
            width=26,
        )
        act_style = "bold orange_red1" if "THROTTLE" in hw.governor_action else "bold spring_green3"
        vram_detail = (
            f"[{vram_style}]{hw.vram_used_mb:.0f} MB / {hw.vram_total_mb:.0f} MB ({vram_pct:.1f}%)[/{vram_style}]  "
            f"[dim]|[/dim] 90% Hard Cap: [turquoise2]{hw.vram_hard_cap_mb or 0.0:.0f} MB[/turquoise2]  "
            f"[dim]|[/dim] Headroom: [{vram_style}]{hw.vram_headroom_mb or 0.0:.0f} MB[/{vram_style}]  "
            f"[dim]|[/dim] Action: [{act_style}]{hw.governor_action}[/{act_style}]"
        )
        vram_row = Table.grid(expand=True, padding=(0, 1))
        vram_row.add_column(width=28)
        vram_row.add_column(ratio=1)
        vram_row.add_row(vram_bar, vram_detail)
        grid.add_row("GPU VRAM (90%)", vram_row)

        g_temp_val = hw.gpu_temperature_c
        g_temp_txt = f"{g_temp_val:.1f}°C" if g_temp_val is not None else "N/A"
        if hw.gpu_thermal_status == "CRITICAL":
            g_badge = "[bold orange_red1]CRITICAL (>=90°C)[/bold orange_red1]"
            g_color = "bold orange_red1"
        elif hw.gpu_thermal_status == "WARM":
            g_badge = "[bold gold1]WARM (>=83°C)[/bold gold1]"
            g_color = "bold gold1"
        else:
            g_badge = "[bold spring_green3]NORMAL (<83°C)[/bold spring_green3]"
            g_color = "bold spring_green3"

        g_margin = f" (Margin: +{83.0 - g_temp_val:.1f}°C to soft limit)" if g_temp_val is not None else ""
        cg_badge = (
            "[bold spring_green3]ACTIVE (Replayed)[/bold spring_green3]"
            if hw.cuda_graphs_active
            else "[dim]OFF (Eager)[/dim]"
        )
        gpu_exec_txt = (
            f"Temp: [{g_color}]{g_temp_txt}[/{g_color}] [{g_badge}]{g_margin}  "
            f"[dim]|[/dim] GPU Load: [white]{hw.gpu_utilization_pct or 0.0:.0f}%[/white]  "
            f"[dim]|[/dim] Batched Models: [bold bright_cyan]M={hw.active_batched_models}[/bold bright_cyan]  "
            f"[dim]|[/dim] CUDAGraph: {cg_badge}"
        )
        grid.add_row("GPU Preserved", gpu_exec_txt)

    return Panel(
        grid,
        title=f"[bold {border_style}]Hardware Telemetry & Resource Health[/bold {border_style}]",
        border_style=border_style,
        padding=(0, 1),
    )


def render_dashboard_frame(
    view: DashboardSnapshotView,
    *,
    config: DashboardConfig | None = None,
) -> RenderableType:
    """Build the complete Channel 2 Rich renderable from DashboardSnapshotView and DashboardConfig."""
    active_cfg = config if config is not None else DashboardConfig()
    if view.state is None:
        return _render_waiting_panel(view, active_cfg.theme)

    state = view.state
    return Group(
        _render_setup_panel(view, state, active_cfg.theme),
        _render_hardware_telemetry_panel(state, active_cfg.theme),
        _render_progress_panel(view, state, active_cfg.theme),
        _render_happening_now_panel(state, active_cfg.theme),
        _render_comparison_panel(state, active_cfg),
    )
