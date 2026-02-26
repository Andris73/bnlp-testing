"""BookNLP processing for full books and chapters."""

import json
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@contextmanager
def _relaxed_state_dict_loading():
    """Temporarily allow mismatched keys in torch state dicts.

    Newer transformers (>=4.31) removed position_ids from BertEmbeddings,
    but BookNLP's saved weights still contain that key. This patches
    load_state_dict to use strict=False for the duration of the block.
    """
    import torch

    original = torch.nn.Module.load_state_dict

    def _patched(self, state_dict, strict=True, **kwargs):
        return original(self, state_dict, strict=False, **kwargs)

    torch.nn.Module.load_state_dict = _patched
    try:
        yield
    finally:
        torch.nn.Module.load_state_dict = original


@dataclass
class BookNLPResult:
    """Stores BookNLP processing results."""

    book_id: str
    tokens: List[Dict[str, Any]]
    entities: List[Dict[str, Any]]
    quotes: List[Dict[str, Any]]
    characters: Dict[str, Any]
    chapter_number: Optional[int] = None


class BookNLPProcessor:
    """Process books and chapters using BookNLP."""

    def __init__(
        self,
        workspace_dir: Path,
        model: str = "big",
        pipeline: str = "entity,quote,supersense,event,coref",
        load_model: bool = True,
    ):
        """Initialize the BookNLP processor.

        Args:
            workspace_dir: Directory to store BookNLP outputs
            model: Model size ("big" or "small")
            pipeline: Pipeline components to run
            load_model: Whether to load the BookNLP model. Set False when
                        only reading existing results from disk.
        """
        self.workspace_dir = workspace_dir
        self.model = model
        self.pipeline = pipeline

        self.full_book_dir = workspace_dir / "full_book"
        self.full_book_dir.mkdir(parents=True, exist_ok=True)

        self._booknlp = None
        if load_model:
            self._load_booknlp()

    def _load_booknlp(self):
        """Load BookNLP library."""
        try:
            from booknlp.booknlp import BookNLP

            model_params = {"pipeline": self.pipeline, "model": self.model}
            with _relaxed_state_dict_loading():
                self._booknlp = BookNLP("en", model_params)
            logger.info(
                f"Loaded BookNLP with model={self.model}, pipeline={self.pipeline}"
            )
        except ImportError as e:
            logger.error(f"Failed to import BookNLP: {e}")
            raise ImportError("BookNLP not installed. Run: pip install booknlp")

    def process_full_book(
        self, text_file: Path, book_id: str, force: bool = False
    ) -> BookNLPResult:
        """Process the full book with BookNLP.

        Args:
            text_file: Path to the text file
            book_id: Identifier for the book
            force: Force reprocessing even if output exists

        Returns:
            BookNLPResult object
        """
        output_dir = self.full_book_dir

        if self._outputs_exist(output_dir, book_id) and not force:
            logger.info(f"Using existing BookNLP results for full book")
            return self._load_result(output_dir, book_id, chapter_number=None)

        if self._booknlp is None:
            raise RuntimeError(
                "BookNLP model not loaded. Initialize with load_model=True to process new files."
            )

        logger.info(f"Processing full book with BookNLP...")

        try:
            with _relaxed_state_dict_loading():
                self._booknlp.process(str(text_file), str(output_dir), book_id)
            logger.info(f"BookNLP processing complete for full book")
        except Exception as e:
            logger.error(f"BookNLP processing failed: {e}")
            raise

        return self._load_result(output_dir, book_id, chapter_number=None)

    def process_chapter(
        self, chapter_text: Path, chapter_number: int, force: bool = False
    ) -> BookNLPResult:
        """Process a single chapter with BookNLP.

        Args:
            chapter_text: Path to the chapter text file
            chapter_number: Chapter number
            force: Force reprocessing even if output exists

        Returns:
            BookNLPResult object
        """
        chapter_dir = self.workspace_dir / "chapters" / f"chapter_{chapter_number:03d}"
        chapter_dir.mkdir(parents=True, exist_ok=True)

        book_id = f"chapter_{chapter_number:03d}"

        if self._outputs_exist(chapter_dir, book_id) and not force:
            logger.info(f"Using existing BookNLP results for chapter {chapter_number}")
            return self._load_result(
                chapter_dir, book_id, chapter_number=chapter_number
            )

        if self._booknlp is None:
            raise RuntimeError(
                "BookNLP model not loaded. Initialize with load_model=True to process new files."
            )

        logger.info(f"Processing chapter {chapter_number} with BookNLP...")

        try:
            with _relaxed_state_dict_loading():
                self._booknlp.process(str(chapter_text), str(chapter_dir), book_id)
            logger.info(f"BookNLP processing complete for chapter {chapter_number}")
        except Exception as e:
            logger.error(f"BookNLP processing failed for chapter {chapter_number}: {e}")
            raise

        return self._load_result(chapter_dir, book_id, chapter_number=chapter_number)

    def _outputs_exist(self, output_dir: Path, book_id: str) -> bool:
        """Check if BookNLP outputs already exist.

        Args:
            output_dir: Output directory
            book_id: Book identifier

        Returns:
            True if outputs exist
        """
        required_files = [
            output_dir / f"{book_id}.tokens",
            output_dir / f"{book_id}.quotes",
            output_dir / f"{book_id}.entities",
            output_dir / f"{book_id}.book",
        ]
        return all(f.exists() for f in required_files)

    def _load_result(
        self, output_dir: Path, book_id: str, chapter_number: Optional[int] = None
    ) -> BookNLPResult:
        """Load BookNLP results from output files.

        Args:
            output_dir: Output directory
            book_id: Book identifier
            chapter_number: Chapter number if applicable

        Returns:
            BookNLPResult object
        """
        tokens_file = output_dir / f"{book_id}.tokens"
        quotes_file = output_dir / f"{book_id}.quotes"
        entities_file = output_dir / f"{book_id}.entities"
        book_file = output_dir / f"{book_id}.book"

        tokens = self._read_tsv(tokens_file) if tokens_file.exists() else []
        quotes = self._read_tsv(quotes_file) if quotes_file.exists() else []
        entities = self._read_tsv(entities_file) if entities_file.exists() else []

        characters = {}
        if book_file.exists():
            with open(book_file, "r", encoding="utf-8") as f:
                characters = json.load(f)

        return BookNLPResult(
            book_id=book_id,
            tokens=tokens,
            entities=entities,
            quotes=quotes,
            characters=characters,
            chapter_number=chapter_number,
        )

    def _read_tsv(self, file_path: Path) -> List[Dict[str, Any]]:
        """Read a TSV file into a list of dictionaries.

        Args:
            file_path: Path to TSV file

        Returns:
            List of row dictionaries
        """
        if not file_path.exists():
            return []

        rows = []
        with open(file_path, "r", encoding="utf-8") as f:
            headers = f.readline().strip().split("\t")
            for line in f:
                values = line.strip().split("\t")
                if len(values) == len(headers):
                    rows.append(dict(zip(headers, values)))

        return rows

    def get_character_list(self, result: BookNLPResult) -> Dict[str, Dict]:
        """Get character information from BookNLP results.

        Args:
            result: BookNLP result object

        Returns:
            Dictionary mapping character IDs to character info
        """
        characters = {}

        if not result.characters:
            return characters

        for char_id, char_data in result.characters.items():
            if isinstance(char_data, dict):
                names = char_data.get("names", [])
                if names:
                    characters[char_id] = {
                        "id": char_id,
                        "names": [n.get("text", "") for n in names],
                        "referentialGender": char_data.get(
                            "referentialGender", "unknown"
                        ),
                        "count": char_data.get("count", 0),
                    }

        return characters

    def get_quotes_with_speakers(self, result: BookNLPResult) -> List[Dict]:
        """Extract quotes with speaker information.

        Args:
            result: BookNLP result object

        Returns:
            List of quote dictionaries with speaker info
        """
        quotes = []

        for quote in result.quotes:
            quote_id = quote.get("quote_id", "")
            start = int(quote.get("start_token", 0))
            end = int(quote.get("end_token", 0))
            speaker_id = quote.get("char_id", "")
            mention = quote.get("mention", "")
            quote_text = quote.get("quote", "")

            quotes.append(
                {
                    "quote_id": quote_id,
                    "start_token": start,
                    "end_token": end,
                    "speaker_id": speaker_id,
                    "mention": mention,
                    "quote_text": quote_text,
                    "chapter": result.chapter_number,
                }
            )

        return quotes

    def get_all_quotes_for_book(self) -> List[Dict]:
        """Get all quotes from full book processing.

        Returns:
            List of all quotes with speaker info
        """
        result = self._load_result(self.full_book_dir, self.workspace_dir.name)
        return self.get_quotes_with_speakers(result)