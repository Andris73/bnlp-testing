"""Chapter extraction from converted text files."""

import re
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Chapter:
    """Represents a chapter in the book."""

    number: int
    title: str
    text: str
    start_char: int
    end_char: int


@dataclass
class Chunk:
    """Represents a chunk of a chapter for processing."""

    chapter_number: int
    chunk_index: int
    text: str
    start_token: int
    end_token: int


class ChapterExtractor:
    """Extract and manage chapters from book text."""

    CHAPTER_PATTERNS = [
        # Chapter X or Chapter the X
        r"^Chapter\s+(\d+|One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Eleven|Twelve)",
        r"^Chapter\s+the\s+(\d+|One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten)",
        # CHAPTER X (all caps)
        r"^CHAPTER\s+(\d+|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN)",
        # Roman numerals: Chapter I, Chapter IV, etc.
        r"^Chapter\s+([IVXLCDM]+)",
        # Part X: Part One, Part Two, etc.
        r"^Part\s+(\d+|One|Two|Three|Four|Five)",
        r"^PART\s+(\d+|ONE|TWO|THREE|FOUR|FIVE)",
        # Book X, Book the First, etc.
        r"^Book\s+(\d+|One|Two|Three|Four|Five)",
        # Volume I, Volume the First, etc.
        r"^Volume\s+(\d+|One|Two|Three|Four|Five)",
    ]

    def __init__(self, workspace_dir: Path):
        """Initialize the chapter extractor.

        Args:
            workspace_dir: Directory to store extracted chapters
        """
        self.workspace_dir = workspace_dir
        self.chapters_dir = workspace_dir / "chapters"
        self.chapters: List[Chapter] = []
        self._compiled_patterns = [
            re.compile(p, re.MULTILINE | re.IGNORECASE) for p in self.CHAPTER_PATTERNS
        ]
        self._migrate_flat_chapters()

    def extract(self, text: str, force: bool = False) -> List[Chapter]:
        """Extract chapters from text.

        Args:
            text: The full text of the book
            force: Force re-extraction even if chapters already exist

        Returns:
            List of Chapter objects
        """
        if self.chapters and not force:
            logger.info(f"Using existing {len(self.chapters)} chapters")
            return self.chapters

        self.chapters = self._find_chapters(text)

        if not self.chapters:
            logger.warning(
                "No chapters detected, treating entire text as single chapter"
            )
            self.chapters = [
                Chapter(
                    number=1,
                    title="Full Text",
                    text=text,
                    start_char=0,
                    end_char=len(text),
                )
            ]

        self._save_chapters()
        logger.info(f"Extracted {len(self.chapters)} chapters")
        return self.chapters

    def _find_chapters(self, text: str) -> List[Chapter]:
        """Find all chapters in the text.

        Args:
            text: The full text of the book

        Returns:
            List of Chapter objects
        """
        chapter_starts = []

        for pattern in self._compiled_patterns:
            for match in pattern.finditer(text):
                chapter_starts.append((match.start(), match.group(0)))

        if not chapter_starts:
            return []

        chapter_starts.sort(key=lambda x: x[0])

        unique_starts = []
        prev_pos = -1
        for pos, title in chapter_starts:
            if pos > prev_pos + 10:
                unique_starts.append((pos, title))
                prev_pos = pos

        chapters = []
        for i, (start_pos, title) in enumerate(unique_starts):
            end_pos = (
                unique_starts[i + 1][0] if i + 1 < len(unique_starts) else len(text)
            )

            chapter_text = text[start_pos:end_pos].strip()

            chapter_num = self._extract_chapter_number(title)

            chapters.append(
                Chapter(
                    number=chapter_num,
                    title=title.strip(),
                    text=chapter_text,
                    start_char=start_pos,
                    end_char=end_pos,
                )
            )

        return chapters

    def _extract_chapter_number(self, title: str) -> int:
        """Extract numeric chapter number from title.

        Args:
            title: Chapter title string

        Returns:
            Numeric chapter number
        """
        num_words = {
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
            "eight": 8,
            "nine": 9,
            "ten": 10,
            "eleven": 11,
            "twelve": 12,
        }

        roman_numerals = {
            "i": 1,
            "ii": 2,
            "iii": 3,
            "iv": 4,
            "v": 5,
            "vi": 6,
            "vii": 7,
            "viii": 8,
            "ix": 9,
            "x": 10,
            "xi": 11,
            "xii": 12,
            "xiii": 13,
            "xiv": 14,
            "xv": 15,
        }

        numbers = re.findall(r"\d+", title)
        if numbers:
            return int(numbers[0])

        words = re.findall(r"[a-zA-Z]+", title.lower())
        for word in words:
            if word in num_words:
                return num_words[word]
            if word in roman_numerals:
                return roman_numerals[word]

        return 1

    def _migrate_flat_chapters(self):
        """Move any legacy flat chapter_NNN.txt files into chapter_NNN/ subdirs."""
        if not self.chapters_dir.exists():
            return

        for old_file in sorted(self.chapters_dir.glob("chapter_*.txt")):
            chapter_num = int(old_file.stem.split("_")[1])
            new_file = self._chapter_txt_path(chapter_num)
            if new_file == old_file or new_file.exists():
                continue
            new_file.parent.mkdir(parents=True, exist_ok=True)
            old_file.rename(new_file)
            logger.info(f"Migrated {old_file.name} -> {new_file.relative_to(self.workspace_dir)}")

    def _chapter_txt_path(self, chapter_number: int) -> Path:
        """Get the path to a chapter's text file.

        Args:
            chapter_number: The chapter number

        Returns:
            Path to chapter_NNN/chapter_NNN.txt inside chapters_dir
        """
        name = f"chapter_{chapter_number:03d}"
        return self.chapters_dir / name / f"{name}.txt"

    def _save_chapters(self):
        """Save chapter texts to files."""
        for chapter in self.chapters:
            chapter_file = self._chapter_txt_path(chapter.number)
            chapter_file.parent.mkdir(parents=True, exist_ok=True)
            with open(chapter_file, "w", encoding="utf-8") as f:
                f.write(chapter.text)

            logger.debug(f"Saved chapter {chapter.number} to {chapter_file}")

    def create_chunks(
        self, chapter: Chapter, chunk_size: int = 4000, overlap: int = 500
    ) -> List[Chunk]:
        """Split a chapter into chunks for processing.

        Args:
            chapter: The chapter to split
            chunk_size: Target size of each chunk in tokens
            overlap: Number of tokens to overlap between chunks

        Returns:
            List of Chunk objects
        """
        words = chapter.text.split()
        chunks = []

        start_idx = 0
        chunk_idx = 0

        while start_idx < len(words):
            end_idx = min(start_idx + chunk_size, len(words))
            chunk_text = " ".join(words[start_idx:end_idx])

            chunks.append(
                Chunk(
                    chapter_number=chapter.number,
                    chunk_index=chunk_idx,
                    text=chunk_text,
                    start_token=start_idx,
                    end_token=end_idx,
                )
            )

            start_idx = end_idx - overlap
            if start_idx <= chunks[-1].start_token:
                start_idx = chunks[-1].start_token + 1

            chunk_idx += 1

        return chunks

    def get_chapter_text(self, chapter_number: int) -> Optional[str]:
        """Get the text of a specific chapter.

        Args:
            chapter_number: The chapter number to retrieve

        Returns:
            The chapter text or None if not found
        """
        chapter_file = self._chapter_txt_path(chapter_number)
        if chapter_file.exists():
            with open(chapter_file, "r", encoding="utf-8") as f:
                return f.read()
        return None

    def get_chapter_dir(self, chapter_number: int) -> Path:
        """Get the directory for a chapter's processing outputs.

        Args:
            chapter_number: The chapter number

        Returns:
            Path to the chapter directory
        """
        chapter_dir = self.chapters_dir / f"chapter_{chapter_number:03d}"
        chapter_dir.mkdir(parents=True, exist_ok=True)
        return chapter_dir

    def load_existing_chapters(self) -> List[Chapter]:
        """Load chapters from existing files.

        Returns:
            List of Chapter objects loaded from files
        """
        chapters = []

        if not self.chapters_dir.exists():
            return []

        chapter_files = sorted(self.chapters_dir.glob("chapter_*/chapter_*.txt"))

        for chapter_file in chapter_files:
            with open(chapter_file, "r", encoding="utf-8") as f:
                text = f.read()

            chapter_num = int(chapter_file.stem.split("_")[1])

            chapters.append(
                Chapter(
                    number=chapter_num,
                    title=f"Chapter {chapter_num}",
                    text=text,
                    start_char=0,
                    end_char=len(text),
                )
            )

        self.chapters = chapters
        return chapters
