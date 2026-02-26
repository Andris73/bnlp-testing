"""Progress tracking for the pipeline."""

import json
import logging
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from typing import Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)
console = Console()


@dataclass
class StepProgress:
    """Progress for a single step."""

    name: str
    status: str  # pending, in_progress, completed, failed
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    error: Optional[str] = None
    details: Optional[Dict[str, Any]] = None


class ProgressTracker:
    """Track processing progress and enable resume capability."""

    STEPS = [
        "convert_epub",
        "extract_chapters",
        "booknlp_full",
        "booknlp_chapters",
        "merge_quotes",
        "llm_attribution",
        "export_output",
    ]

    def __init__(self, workspace_dir: Path):
        """Initialize the progress tracker.

        Args:
            workspace_dir: Workspace directory
        """
        self.workspace_dir = workspace_dir
        self.progress_file = workspace_dir / "progress.json"

        self.current_step: Optional[str] = None
        self.step_progress: Dict[str, StepProgress] = {}

        self.total_quotes: int = 0
        self.processed_quotes: int = 0

        self.start_time: Optional[datetime] = None
        self.last_update: Optional[datetime] = None

        self._load()

    def _load(self):
        """Load existing progress from file."""
        if not self.progress_file.exists():
            self._init_progress()
            return

        try:
            with open(self.progress_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.current_step = data.get("current_step")
            self.total_quotes = data.get("total_quotes", 0)
            self.processed_quotes = data.get("processed_quotes", 0)
            self.start_time = (
                datetime.fromisoformat(data["start_time"])
                if data.get("start_time")
                else None
            )
            self.last_update = (
                datetime.fromisoformat(data["last_update"])
                if data.get("last_update")
                else None
            )

            self.step_progress = {}
            for name, progress in data.get("steps", {}).items():
                self.step_progress[name] = StepProgress(**progress)

            logger.info(
                f"Loaded progress: step={self.current_step}, quotes={self.processed_quotes}/{self.total_quotes}"
            )

        except Exception as e:
            logger.warning(f"Failed to load progress: {e}")
            self._init_progress()

    def _init_progress(self):
        """Initialize new progress tracking."""
        self.current_step = None
        self.total_quotes = 0
        self.processed_quotes = 0
        self.start_time = None
        self.last_update = datetime.now()

        self.step_progress = {}
        for step in self.STEPS:
            self.step_progress[step] = StepProgress(name=step, status="pending")

        self._save()

    def start_step(self, step_name: str):
        """Start a new processing step.

        Args:
            step_name: Name of the step
        """
        if step_name not in self.step_progress:
            self.step_progress[step_name] = StepProgress(
                name=step_name, status="pending"
            )

        self.step_progress[step_name].status = "in_progress"
        self.step_progress[step_name].start_time = datetime.now().isoformat()
        self.current_step = step_name

        if self.start_time is None:
            self.start_time = datetime.now()

        self._save()
        logger.info(f"Started step: {step_name}")

    def complete_step(self, step_name: str, details: Optional[Dict[str, Any]] = None):
        """Mark a step as completed.

        Args:
            step_name: Name of the step
            details: Optional step details
        """
        if step_name in self.step_progress:
            self.step_progress[step_name].status = "completed"
            self.step_progress[step_name].end_time = datetime.now().isoformat()
            self.step_progress[step_name].details = details

        self._save()
        logger.info(f"Completed step: {step_name}")

    def fail_step(self, step_name: str, error: str):
        """Mark a step as failed.

        Args:
            step_name: Name of the step
            error: Error message
        """
        if step_name in self.step_progress:
            self.step_progress[step_name].status = "failed"
            self.step_progress[step_name].end_time = datetime.now().isoformat()
            self.step_progress[step_name].error = error

        self._save()
        logger.error(f"Failed step: {step_name} - {error}")

    def update_quote_progress(self, current: int, total: int):
        """Update quote processing progress.

        Args:
            current: Current quote number
            total: Total quotes
        """
        self.processed_quotes = current
        self.total_quotes = total
        self.last_update = datetime.now()
        self._save()

    def get_eta(self) -> Optional[str]:
        """Estimate time remaining.

        Returns:
            ETA string or None
        """
        if self.processed_quotes == 0 or self.start_time is None:
            return None

        elapsed = (datetime.now() - self.start_time).total_seconds()
        rate = self.processed_quotes / elapsed
        remaining = self.total_quotes - self.processed_quotes

        if rate == 0 or remaining <= 0:
            return None

        seconds_remaining = remaining / rate

        hours = int(seconds_remaining // 3600)
        minutes = int((seconds_remaining % 3600) // 60)

        if hours > 0:
            return f"{hours}h {minutes}m"
        return f"{minutes}m"

    def get_progress_summary(self) -> Dict[str, Any]:
        """Get progress summary.

        Returns:
            Summary dict
        """
        completed_steps = sum(
            1 for s in self.step_progress.values() if s.status == "completed"
        )

        return {
            "current_step": self.current_step,
            "completed_steps": completed_steps,
            "total_steps": len(self.STEPS),
            "quotes_processed": self.processed_quotes,
            "quotes_total": self.total_quotes,
            "percent_complete": (self.processed_quotes / self.total_quotes * 100)
            if self.total_quotes > 0
            else 0,
            "eta": self.get_eta(),
            "start_time": self.start_time.isoformat() if self.start_time else None,
        }

    def get_status(self) -> str:
        """Get overall status.

        Returns:
            Status string
        """
        if any(s.status == "failed" for s in self.step_progress.values()):
            return "failed"

        if all(s.status == "completed" for s in self.step_progress.values()):
            return "completed"

        if any(s.status == "in_progress" for s in self.step_progress.values()):
            return "in_progress"

        return "pending"

    def can_resume(self) -> bool:
        """Check if we can resume from current state.

        Returns:
            True if resume is possible
        """
        if self.get_status() == "failed":
            return True

        completed_count = sum(
            1 for s in self.step_progress.values() if s.status == "completed"
        )

        return completed_count > 0

    def get_last_completed_step(self) -> Optional[str]:
        """Get the last completed step name.

        Returns:
            Step name or None
        """
        for step in reversed(self.STEPS):
            if (
                step in self.step_progress
                and self.step_progress[step].status == "completed"
            ):
                return step
        return None

    def get_next_step(self) -> Optional[str]:
        """Get the next step to execute.

        Returns:
            Step name or None if all complete
        """
        for step in self.STEPS:
            if step in self.step_progress:
                status = self.step_progress[step].status
                if status == "pending" or status == "in_progress":
                    return step
        return None

    def reset(self):
        """Reset progress tracking."""
        self._init_progress()
        logger.info("Progress tracking reset")

    def _save(self):
        """Save progress to file."""
        data = {
            "current_step": self.current_step,
            "total_quotes": self.total_quotes,
            "processed_quotes": self.processed_quotes,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "last_update": datetime.now().isoformat(),
            "steps": {name: asdict(prog) for name, prog in self.step_progress.items()},
        }

        with open(self.progress_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def print_progress(self):
        """Print current progress using a rich Panel."""
        summary = self.get_progress_summary()

        table = Table.grid(padding=(0, 1))
        table.add_column(style="bold cyan", justify="right")
        table.add_column()

        table.add_row("Step:", summary["current_step"] or "Starting")
        table.add_row("Steps:", f"{summary['completed_steps']}/{summary['total_steps']}")

        if summary["quotes_total"] > 0:
            table.add_row(
                "Quotes:",
                f"{summary['quotes_processed']}/{summary['quotes_total']} "
                f"({summary['percent_complete']:.1f}%)",
            )

        if summary["eta"]:
            table.add_row("ETA:", summary["eta"])

        console.print(Panel(table, title="[bold]Pipeline Progress[/bold]", expand=False))
