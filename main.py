"""Main CLI entry point for BookNLP Pipeline."""

import argparse
import importlib.util
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.traceback import install as install_rich_traceback

from src.config import get_config
from src.epub_converter import EPUBConverter
from src.pipeline import Pipeline, resume_pipeline
from src.llm_attributor import LLMAttributor
from src.output_formatter import OutputFormatter

console = Console()


def setup_logging(level: str = "INFO"):
    """Configure root logger to use RichHandler with rich tracebacks.

    Args:
        level: Logging level string (DEBUG, INFO, WARNING, ERROR)
    """
    install_rich_traceback(show_locals=True, word_wrap=True)

    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, markup=True, show_path=False)],
    )


def check_dependencies():
    """Check if required dependencies are available."""
    table = Table(title="Dependency Check", show_header=True, header_style="bold cyan")
    table.add_column("Dependency", style="bold")
    table.add_column("Status")
    table.add_column("Notes")

    available, message = EPUBConverter.check_ebook_convert_available()
    if available:
        table.add_row("Calibre (ebook-convert)", "[green]✓ Available[/green]", message)
    else:
        table.add_row("Calibre (ebook-convert)", "[red]✗ Missing[/red]", message)

    booknlp_found = importlib.util.find_spec("booknlp") is not None
    table.add_row(
        "BookNLP",
        "[green]✓ Installed[/green]" if booknlp_found else "[red]✗ Missing[/red]",
        "" if booknlp_found else "pip install booknlp",
    )

    spacy_found = importlib.util.find_spec("spacy") is not None
    table.add_row(
        "spaCy",
        "[green]✓ Installed[/green]" if spacy_found else "[red]✗ Missing[/red]",
        "" if spacy_found else "pip install spacy",
    )

    console.print(table)


def _print_process_header(input_path: Path, output_dir: Path, args) -> None:
    """Print a summary panel before pipeline starts.

    Args:
        input_path: Input EPUB path
        output_dir: Output directory
        args: Parsed CLI arguments
    """
    table = Table.grid(padding=(0, 1))
    table.add_column(style="bold cyan", justify="right")
    table.add_column()
    table.add_row("File:", str(input_path.name))
    table.add_row("Output:", str(output_dir))
    table.add_row("LLM:", f"{args.llm_url} / {args.model}")
    table.add_row("Context:", args.context)
    console.print(Panel(table, title="[bold]BookNLP Pipeline[/bold]", expand=False))


def _print_process_success(status: dict, workspace: Path) -> None:
    """Print success panel with output file list.

    Args:
        status: Pipeline status dict
        workspace: Workspace directory path
    """
    table = Table.grid(padding=(0, 1))
    table.add_column(style="bold cyan", justify="right")
    table.add_column()
    table.add_row("Workspace:", status["workspace"])
    table.add_row("Outputs:", "final_output.json, final_output.csv, final_output.tsv")

    manual_review = workspace / "manual_review.json"
    if manual_review.exists():
        table.add_row(
            "[yellow]Review:[/yellow]",
            f"[yellow]{manual_review.name} — some quotes need manual review[/yellow]",
        )

    console.print(Panel(table, title="[bold green]Processing Complete[/bold green]", expand=False))


def cmd_process(args):
    """Process command handler.

    Args:
        args: Parsed arguments
    """
    input_path = Path(args.input)

    if not input_path.exists():
        console.print(f"[bold red]Error:[/bold red] Input file not found: {input_path}")
        return 1

    if input_path.suffix.lower() != ".epub":
        console.print(f"[bold red]Error:[/bold red] Input file must be an EPUB: {input_path}")
        return 1

    output_dir = Path(args.output_dir) if args.output_dir else Path("workspaces")
    output_dir.mkdir(parents=True, exist_ok=True)

    _print_process_header(input_path, output_dir, args)

    pipeline = Pipeline(
        input_path=input_path,
        output_dir=output_dir,
        llm_url=args.llm_url,
        model=args.model,
        context_mode=args.context,
        chunk_size=args.chunk_size,
        include_narrator=args.include_narrator,
        clean=args.clean,
    )

    success = pipeline.resume() if args.resume else pipeline.run()

    if success:
        status = pipeline.get_status()
        _print_process_success(status, Path(status["workspace"]))
        return 0

    console.print(Panel("[bold red]Processing failed.[/bold red] Check logs above for details.", expand=False))
    return 1


def cmd_resume(args):
    """Resume command handler.

    Args:
        args: Parsed arguments
    """
    workspace_dir = Path(args.workspace)

    if not workspace_dir.exists():
        console.print(f"[bold red]Error:[/bold red] Workspace not found: {workspace_dir}")
        return 1

    console.print(f"Resuming: [bold]{workspace_dir.name}[/bold]")

    success = resume_pipeline(workspace_dir)

    if success:
        console.print("[bold green]Resume complete![/bold green]")
        return 0

    console.print("[bold red]Resume failed.[/bold red]")
    return 1


def cmd_manual_review(args):
    """Manual review command handler.

    Args:
        args: Parsed arguments
    """
    workspace_dir = Path(args.workspace)

    if not workspace_dir.exists():
        console.print(f"[bold red]Error:[/bold red] Workspace not found: {workspace_dir}")
        return 1

    manual_review_file = workspace_dir / "manual_review.json"
    if not manual_review_file.exists():
        console.print(f"[yellow]No manual review file found:[/yellow] {manual_review_file}")
        return 1

    console.print("Applying manual review corrections...")

    attributor = LLMAttributor(
        workspace_dir,
        args.llm_url or get_config().get("llm.default_url"),
        args.model or get_config().get("llm.default_model"),
    )

    results = attributor.apply_manual_review()
    console.print(f"Applied corrections to [bold]{len(results)}[/bold] quotes")

    output_json = workspace_dir / "final_output.json"
    formatter = OutputFormatter(workspace_dir)
    formatter.set_results(results)
    formatter.export(output_json, "json")

    console.print(f"Updated: [bold]{output_json}[/bold]")
    return 0


def cmd_status(args):
    """Status command handler.

    Args:
        args: Parsed arguments
    """
    workspace_dir = Path(args.workspace)

    if not workspace_dir.exists():
        console.print(f"[bold red]Error:[/bold red] Workspace not found: {workspace_dir}")
        return 1

    from src.progress_tracker import ProgressTracker

    progress = ProgressTracker(workspace_dir)
    summary = progress.get_progress_summary()
    overall = progress.get_status()

    status_colour = {"completed": "green", "failed": "red", "in_progress": "yellow"}.get(overall, "white")

    table = Table.grid(padding=(0, 1))
    table.add_column(style="bold cyan", justify="right")
    table.add_column()
    table.add_row("Current step:", summary["current_step"] or "None")
    table.add_row("Steps:", f"{summary['completed_steps']}/{summary['total_steps']}")
    table.add_row("Quotes:", f"{summary['quotes_processed']}/{summary['quotes_total']}")
    table.add_row("Progress:", f"{summary['percent_complete']:.1f}%")
    table.add_row("ETA:", summary["eta"] or "N/A")
    table.add_row("Status:", f"[{status_colour}]{overall}[/{status_colour}]")

    console.print(Panel(table, title=f"[bold]{workspace_dir.name}[/bold]", expand=False))
    return 0


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="BookNLP Pipeline - Process books with BookNLP and LLM speaker attribution",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    process_parser = subparsers.add_parser("process", help="Process an EPUB file")
    process_parser.add_argument("input", help="Input EPUB file")
    process_parser.add_argument("--output-dir", "-o", help="Output directory")
    process_parser.add_argument("--llm-url", default="http://mtp-2:11434", help="Ollama URL")
    process_parser.add_argument("--model", default="qwen3:32b", help="LLM model")
    process_parser.add_argument(
        "--context",
        choices=["paragraph", "chapter", "chunk"],
        default="paragraph",
        help="Context mode",
    )
    process_parser.add_argument("--chunk-size", type=int, default=4000, help="Chunk size (tokens)")
    process_parser.add_argument("--include-narrator", action="store_true", help="Include narrator character")
    process_parser.add_argument("--clean", action="store_true", help="Clean workspace before processing")
    process_parser.add_argument("--resume", action="store_true", help="Resume interrupted processing")
    process_parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )

    resume_parser = subparsers.add_parser("resume", help="Resume interrupted processing")
    resume_parser.add_argument("workspace", help="Workspace directory")
    resume_parser.add_argument("--llm-url", help="Ollama URL")
    resume_parser.add_argument("--model", help="LLM model")
    resume_parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )

    review_parser = subparsers.add_parser("manual-review", help="Apply manual review corrections")
    review_parser.add_argument("workspace", help="Workspace directory")
    review_parser.add_argument("--llm-url", help="Ollama URL")
    review_parser.add_argument("--model", help="LLM model")

    status_parser = subparsers.add_parser("status", help="Show processing status")
    status_parser.add_argument("workspace", help="Workspace directory")

    subparsers.add_parser("check", help="Check dependencies")

    args = parser.parse_args()

    if args.command == "check":
        check_dependencies()
        return 0

    if args.command is None:
        parser.print_help()
        return 1

    log_level = getattr(args, "log_level", "INFO")
    if not isinstance(log_level, str):
        log_level = "INFO"
    setup_logging(log_level)

    commands = {
        "process": cmd_process,
        "resume": cmd_resume,
        "manual-review": cmd_manual_review,
        "status": cmd_status,
    }

    handler = commands.get(args.command)
    if handler:
        return handler(args)

    return 0


if __name__ == "__main__":
    sys.exit(main())
