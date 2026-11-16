"""Terminal 2 CLI entrypoint launching the live SFF-OD Rich dashboard."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rich.console import Console
from rich.live import Live

from src.external.dashboard.rich_dashboard import render_dashboard_frame
from src.external.dashboard.state_reader import DashboardStateReader
from src.infrastructure.persistence.progress_snapshot_store import JsonProgressSnapshotStore
from src.infrastructure.tracking.hardware_telemetry_tracker import HardwareTelemetryTracker
from src.shared_helpers.config_loader import load_yaml_file
from src.shared_helpers.dashboard_config_loader import load_dashboard_config


def _default_snapshot_path(config_root: str = "configs") -> str:
    default_yaml = Path(config_root) / "default.yaml"
    if not default_yaml.exists():
        return "logs/progress_state.json"
    raw = load_yaml_file(default_yaml)
    logs_dir = str(raw.get("paths", {}).get("logs_dir", "logs"))
    filename = str(raw.get("monitoring", {}).get("progress_state_filename", "progress_state.json"))
    return str(Path(logs_dir) / filename)


def _default_refresh_hz(config_root: str = "configs") -> float:
    default_yaml = Path(config_root) / "default.yaml"
    if not default_yaml.exists():
        return 4.0
    raw = load_yaml_file(default_yaml)
    return float(raw.get("monitoring", {}).get("refresh_hz", 4.0))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch the SFF-OD Channel 2 Live Rich Dashboard (Terminal 2)."
    )
    parser.add_argument(
        "--dashboard-config",
        default=None,
        help="Path to dashboard YAML config (defaults to configs/external/dashboard.yaml).",
    )
    parser.add_argument(
        "--snapshot",
        default=None,
        help="Path to ProgressState JSON snapshot (defaults to configs/default.yaml monitoring path).",
    )
    parser.add_argument(
        "--refresh-hz",
        type=float,
        default=None,
        help="Dashboard polling/refresh frequency in Hz (defaults to dashboard config).",
    )
    parser.add_argument(
        "--stale-sec",
        type=float,
        default=None,
        help="Seconds without heartbeat before marking an active run STALE.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Render a single outcome frame to stdout and exit.",
    )
    args = parser.parse_args(argv)

    dash_cfg = load_dashboard_config(args.dashboard_config)
    snapshot_path = args.snapshot or _default_snapshot_path()
    refresh_hz = args.refresh_hz or dash_cfg.refresh_hz or _default_refresh_hz()
    stale_after_sec = args.stale_sec if args.stale_sec is not None else dash_cfg.stale_after_sec
    poll_interval = 1.0 / max(refresh_hz, 0.5)

    hw_tracker = HardwareTelemetryTracker()
    store = JsonProgressSnapshotStore(snapshot_path)
    reader = DashboardStateReader(
        snapshot_store=store,
        snapshot_location=snapshot_path,
        stale_after_sec=stale_after_sec,
        hardware_tracker=hw_tracker,
    )
    console = Console()

    if args.once:
        console.print(render_dashboard_frame(reader.read_view(), config=dash_cfg))
        return 0

    try:
        with Live(
            render_dashboard_frame(reader.read_view(), config=dash_cfg),
            console=console,
            refresh_per_second=refresh_hz,
            screen=True,
        ) as live:
            while True:
                live.update(render_dashboard_frame(reader.read_view(), config=dash_cfg))
                time.sleep(poll_interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
