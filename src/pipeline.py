"""Main pipeline orchestration."""

import logging
import shutil
from pathlib import Path
from typing import Dict, Optional, List
from datetime import datetime

from .config import get_config
from .epub_converter import EPUBConverter
from .chapter_extractor import ChapterExtractor, Chapter
from .booknlp_processor import BookNLPProcessor
from .quote_merger import QuoteMerger
from .llm_attributor import LLMAttributor
from .progress_tracker import ProgressTracker
from .output_formatter import OutputFormatter

logger = logging.getLogger(__name__)


class Pipeline:
    """Main pipeline orchestrator."""

    def __init__(
        self,
        input_path: Path,
        output_dir: Path,
        llm_url: str = None,
        model: str = None,
        context_mode: str = None,
        chunk_size: int = None,
        include_narrator: bool = None,
        clean: bool = False,
    ):
        """Initialize the pipeline.

        Args:
            input_path: Path to input EPUB
            output_dir: Directory for outputs
            llm_url: Ollama server URL
            model: Model name
            context_mode: Context mode (paragraph, chapter, chunk)
            chunk_size: Chunk size for chunk mode
            include_narrator: Include narrator character
            clean: Clean workspace before starting
        """
        self.config = get_config()

        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)

        self.llm_url = llm_url or self.config.get("llm.default_url")
        self.model = model or self.config.get("llm.default_model")
        self.context_mode = context_mode or self.config.get("processing.context_mode")
        self.chunk_size = chunk_size or self.config.get("processing.chunk_size")
        self.include_narrator = (
            include_narrator
            if include_narrator is not None
            else self.config.get("processing.include_narrator")
        )

        self.book_id = self.input_path.stem

        self.workspace_dir = self.output_dir / "workspaces" / self.book_id

        if clean and self.workspace_dir.exists():
            shutil.rmtree(self.workspace_dir)

        self.workspace_dir.mkdir(parents=True, exist_ok=True)

        self.progress = ProgressTracker(self.workspace_dir)

        self.full_text = ""
        self.chapters: List[Chapter] = []
        self.merged_quotes = []
        self.full_book_result = None
        self.chapter_results: dict = {}
        self._processor: Optional[BookNLPProcessor] = None

    def run(self) -> bool:
        """Run the complete pipeline.

        Returns:
            True if successful
        """
        logger.info(f"Starting pipeline for {self.book_id}")

        try:
            if not self._should_process_step("convert_epub"):
                self._convert_epub()
            elif not self.full_text:
                self._restore_full_text()

            if not self._should_process_step("extract_chapters"):
                self._extract_chapters()
            elif not self.chapters:
                self._restore_chapters()

            if not self._should_process_step("booknlp_full"):
                self._process_full_book()

            if not self._should_process_step("booknlp_chapters"):
                self._process_chapters()

            if not self._should_process_step("merge_quotes"):
                self._merge_quotes()

            if not self._should_process_step("llm_attribution"):
                self._llm_attribute()

            if not self._should_process_step("export_output"):
                self._export_results()

            logger.info("Pipeline completed successfully!")
            return True

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            self.progress.fail_step(self.progress.current_step or "unknown", str(e))
            return False

    def _restore_full_text(self):
        """Load full text from disk when convert_epub was already completed."""
        text_file = self.workspace_dir / "converted.txt"
        if text_file.exists():
            self.full_text = text_file.read_text(encoding="utf-8")
            logger.debug("Restored full_text from converted.txt")

    def _restore_chapters(self):
        """Load chapters from disk when extract_chapters was already completed."""
        extractor = ChapterExtractor(self.workspace_dir)
        self.chapters = extractor.load_existing_chapters()
        logger.debug(f"Restored {len(self.chapters)} chapters from disk")

    def _should_process_step(self, step_name: str) -> bool:
        """Check if a step should be processed.

        Args:
            step_name: Name of the step

        Returns:
            True if step is already completed
        """
        if step_name in self.progress.step_progress:
            return self.progress.step_progress[step_name].status == "completed"
        return False

    def _convert_epub(self):
        """Convert EPUB to text."""
        self.progress.start_step("convert_epub")

        converter = EPUBConverter(self.workspace_dir)

        converter.copy_original(self.input_path)

        success, message = converter.convert(self.input_path)

        if success:
            self.full_text = converter.get_converted_text() or ""
            self.progress.complete_step("convert_epub", {"chars": len(self.full_text)})
        else:
            self.progress.fail_step("convert_epub", message)
            raise RuntimeError(f"EPUB conversion failed: {message}")

    def _extract_chapters(self):
        """Extract chapters from text."""
        self.progress.start_step("extract_chapters")

        extractor = ChapterExtractor(self.workspace_dir)
        chapters = extractor.extract(self.full_text)

        self.chapters = chapters
        self.progress.complete_step("extract_chapters", {"chapters": len(chapters)})

    def _get_processor(self) -> BookNLPProcessor:
        """Return the shared BookNLPProcessor, creating it once if needed."""
        if self._processor is None:
            self._processor = BookNLPProcessor(
                self.workspace_dir,
                model=self.config.get("booknlp.model"),
                pipeline=self.config.get("booknlp.pipeline"),
            )
        return self._processor

    def _process_full_book(self):
        """Process full book with BookNLP. Skips if text exceeds max_text_length."""
        self.progress.start_step("booknlp_full")

        max_length = self.config.get("booknlp.max_text_length", 9500000)
        text_length = len(self.full_text) if self.full_text else 0

        if text_length > max_length:
            logger.warning(
                f"Text length ({text_length:,} chars) exceeds max_text_length "
                f"({max_length:,}). Skipping full-book BookNLP — will use "
                f"chapter-level results only."
            )
            self.full_book_result = None
            self.progress.complete_step(
                "booknlp_full",
                {"skipped": True, "reason": "text_too_large", "text_length": text_length},
            )
            return

        processor = self._get_processor()

        text_file = self.workspace_dir / "converted.txt"
        result = processor.process_full_book(text_file, self.book_id)
        self.full_book_result = result
        self.progress.complete_step(
            "booknlp_full",
            {"quotes": len(result.quotes), "characters": len(result.characters)},
        )

    def _process_chapters(self):
        """Process each chapter with BookNLP."""
        self.progress.start_step("booknlp_chapters")

        processor = self._get_processor()

        chapter_count = len(self.chapters)

        for i, chapter in enumerate(self.chapters):
            chapter_file = (
                self.workspace_dir / "chapters" / f"chapter_{chapter.number:03d}" / f"chapter_{chapter.number:03d}.txt"
            )

            if not chapter_file.exists():
                logger.warning(f"Chapter file not found: {chapter_file}")
                continue

            try:
                result = processor.process_chapter(chapter_file, chapter.number)
                self.chapter_results[chapter.number] = result
                logger.info(f"Processed chapter {chapter.number}/{chapter_count}")
            except Exception as e:
                logger.error(f"Failed to process chapter {chapter.number}: {e}")

        self.progress.complete_step("booknlp_chapters", {"chapters": chapter_count})

    def _load_results_from_cache(self, processor: BookNLPProcessor) -> tuple:
        """Load full book and chapter results from disk cache for resume scenarios.

        Args:
            processor: BookNLPProcessor instance to load results with

        Returns:
            Tuple of (full_result, chapter_results_dict)
        """
        full_result = processor.process_full_book(
            self.workspace_dir / "converted.txt", self.book_id, force=False
        )

        chapter_results = {}
        for chapter in self.chapters:
            chapter_file = (
                self.workspace_dir / "chapters"
                / f"chapter_{chapter.number:03d}"
                / f"chapter_{chapter.number:03d}.txt"
            )
            chapter_results[chapter.number] = processor.process_chapter(
                chapter_file, chapter.number, force=False
            )

        return full_result, chapter_results

    def _merge_quotes(self):
        """Merge full book and chapter results."""
        self.progress.start_step("merge_quotes")

        processor = BookNLPProcessor(self.workspace_dir, load_model=False)
        merger = QuoteMerger(self.workspace_dir)
        extractor = ChapterExtractor(self.workspace_dir)

        # Use in-memory results from earlier steps; fall back to disk cache on resume
        full_result = self.full_book_result
        chapter_results = self.chapter_results

        if not chapter_results:
            logger.info("Loading BookNLP results from cache (resume scenario)")
            cached_full, chapter_results = self._load_results_from_cache(processor)
            if full_result is None:
                full_result = cached_full

        chapter_quotes = {}
        chapter_chars = {}
        chapter_boundaries = {}

        for chapter in self.chapters:
            chapter_result = chapter_results.get(chapter.number)
            if chapter_result is None:
                logger.warning(f"No result for chapter {chapter.number}, skipping")
                continue

            chapter_quotes[chapter.number] = processor.get_quotes_with_speakers(
                chapter_result
            )
            chapter_chars[chapter.number] = processor.get_character_list(chapter_result)

            text = extractor.get_chapter_text(chapter.number)
            token_count = len(text.split()) if text else 0
            chapter_boundaries[chapter.number] = (
                sum(chapter_boundaries[c][1] for c in chapter_boundaries)
                if chapter_boundaries
                else 0,
                sum(chapter_boundaries[c][1] for c in chapter_boundaries) + token_count,
            )

        # When full-book was skipped (text too large), merge from chapters only
        if full_result is None:
            logger.info("No full-book result — merging from chapter-level quotes only")
            self.merged_quotes = merger.merge_from_chapters(
                chapter_quotes,
                chapter_chars,
                self.full_text,
                chapter_boundaries,
            )
        else:
            full_quotes = processor.get_quotes_with_speakers(full_result)
            self.merged_quotes = merger.merge(
                full_quotes,
                chapter_quotes,
                full_result.characters,
                chapter_chars,
                self.full_text,
                chapter_boundaries,
            )

        merger.add_context(
            self.merged_quotes,
            self.full_text,
            self.config.get("processing.paragraph_count"),
        )

        self.progress.complete_step("merge_quotes", {"quotes": len(self.merged_quotes)})

    def _aggregate_characters_from_chapters(
        self, processor: BookNLPProcessor
    ) -> Dict[str, Dict]:
        """Build a combined character list from all chapter-level results.

        Args:
            processor: BookNLPProcessor for loading results

        Returns:
            Merged character dictionary
        """
        characters: Dict[str, Dict] = {}
        for chapter in self.chapters:
            chapter_dir = (
                self.workspace_dir / "chapters" / f"chapter_{chapter.number:03d}"
            )
            book_id = f"chapter_{chapter.number:03d}"
            result = processor._load_result(
                chapter_dir, book_id, chapter_number=chapter.number
            )
            for char_id, info in processor.get_character_list(result).items():
                if char_id not in characters:
                    characters[char_id] = info
                else:
                    characters[char_id]["count"] = (
                        characters[char_id].get("count", 0) + info.get("count", 0)
                    )
                    existing_names = set(characters[char_id].get("names", []))
                    for name in info.get("names", []):
                        if name not in existing_names:
                            characters[char_id]["names"].append(name)
        return characters

    def _llm_attribute(self):
        """Perform LLM speaker attribution."""
        self.progress.start_step("llm_attribution")

        processor = BookNLPProcessor(self.workspace_dir, load_model=False)

        # Use full-book characters when available, otherwise aggregate from chapters
        if self.full_book_result is not None:
            characters = processor.get_character_list(self.full_book_result)
        else:
            full_outputs_exist = processor._outputs_exist(
                processor.full_book_dir, self.book_id
            )
            if full_outputs_exist:
                full_result = processor.process_full_book(
                    self.workspace_dir / "converted.txt", self.book_id, force=False
                )
                characters = processor.get_character_list(full_result)
            else:
                logger.info(
                    "No full-book result — aggregating characters from chapters"
                )
                characters = self._aggregate_characters_from_chapters(processor)

        chapter_extractor = ChapterExtractor(self.workspace_dir)
        chapter_texts = {}
        for chapter in self.chapters:
            chapter_texts[chapter.number] = (
                chapter_extractor.get_chapter_text(chapter.number) or ""
            )

        attributor = LLMAttributor(
            self.workspace_dir,
            self.llm_url,
            self.model,
            context_mode=self.context_mode,
            paragraph_count=self.config.get("processing.paragraph_count"),
            include_narrator=self.include_narrator,
        )

        def progress_callback(current, total):
            self.progress.update_quote_progress(current, total)
            if current % 10 == 0:
                summary = self.progress.get_progress_summary()
                logger.info(
                    f"LLM: {current}/{total} quotes ({summary.get('eta', 'N/A')} ETA)"
                )

        results = attributor.attribute_all(
            self.merged_quotes,
            characters,
            self.full_text,
            chapter_texts,
            progress_callback,
        )

        stats = attributor.get_stats()

        self.progress.complete_step("llm_attribution", stats)

    def _export_results(self):
        """Export final results."""
        self.progress.start_step("export_output")

        attributor = LLMAttributor(self.workspace_dir, self.llm_url, self.model)
        results = attributor._load_results()

        formatter = OutputFormatter(self.workspace_dir)
        formatter.set_results(results)

        output_json = self.workspace_dir / "final_output.json"
        formatter.export(output_json, "json")

        output_csv = self.workspace_dir / "final_output.csv"
        formatter.export(output_csv, "csv")

        output_tsv = self.workspace_dir / "final_output.tsv"
        formatter.export(output_tsv, "tsv")

        self.progress.complete_step(
            "export_output",
            {"json": str(output_json), "csv": str(output_csv), "tsv": str(output_tsv)},
        )

    def resume(self) -> bool:
        """Resume from interruption.

        Returns:
            True if successful
        """
        if not self.progress.can_resume():
            logger.warning("Nothing to resume")
            return False

        logger.info(f"Resuming from step: {self.progress.get_next_step()}")
        return self.run()

    def get_status(self) -> dict:
        """Get current status.

        Returns:
            Status dict
        """
        return {
            "book_id": self.book_id,
            "workspace": str(self.workspace_dir),
            "progress": self.progress.get_progress_summary(),
            "status": self.progress.get_status(),
        }


def run_pipeline(input_path: Path, output_dir: Path, **kwargs) -> bool:
    """Run the pipeline.

    Args:
        input_path: Path to input EPUB
        output_dir: Directory for outputs
        **kwargs: Additional pipeline options

    Returns:
        True if successful
    """
    pipeline = Pipeline(input_path, output_dir, **kwargs)
    return pipeline.run()


def resume_pipeline(workspace_dir: Path) -> bool:
    """Resume a pipeline.

    Args:
        workspace_dir: Workspace directory

    Returns:
        True if successful
    """
    progress_file = workspace_dir / "progress.json"

    if not progress_file.exists():
        raise ValueError(f"No progress file found in {workspace_dir}")

    pipeline = Pipeline(Path("resume.epub"), workspace_dir.parent, clean=False)
    pipeline.workspace_dir = workspace_dir
    pipeline.progress = ProgressTracker(workspace_dir)

    return pipeline.resume()
