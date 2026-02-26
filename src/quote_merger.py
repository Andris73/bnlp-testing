"""Merge BookNLP results from full book and chapter processing."""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class MergedQuote:
    """A quote with merged information from full book and chapter processing."""

    quote_id: str
    text: str
    start_token: int
    end_token: int
    chapter: Optional[int]

    full_book_speaker: Optional[str]
    full_book_confidence: float
    full_book_mention: Optional[str]

    chapter_speaker: Optional[str]
    chapter_confidence: float
    chapter_mention: Optional[str]

    speaker_agreement: bool

    quote_type: str  # explicit, anaphoric, implicit

    context_paragraphs: Optional[str] = None
    context_chapter: Optional[str] = None


class QuoteMerger:
    """Merge BookNLP results from full book and chapter processing."""

    def __init__(self, workspace_dir: Path):
        """Initialize the quote merger.

        Args:
            workspace_dir: Workspace directory containing processing results
        """
        self.workspace_dir = workspace_dir
        self.merged_file = workspace_dir / "merged_quotes.json"
        self.chapters_dir = workspace_dir / "chapters"

    def merge(
        self,
        full_book_quotes: List[Dict],
        chapter_quotes: Dict[int, List[Dict]],
        full_book_chars: Dict,
        chapter_chars: Dict[int, Dict],
        text: str,
        chapter_boundaries: Dict[int, tuple],
        force: bool = False,
    ) -> List[MergedQuote]:
        """Merge full book and chapter quotes.

        Args:
            full_book_quotes: Quotes from full book processing
            chapter_quotes: Quotes organized by chapter number
            full_book_chars: Character info from full book
            chapter_chars: Character info organized by chapter
            text: Full book text
            chapter_boundaries: {chapter_num: (start_char, end_char)}
            force: Force remerging even if output exists

        Returns:
            List of MergedQuote objects
        """
        if self.merged_file.exists() and not force:
            logger.info("Loading existing merged quotes")
            return self._load_merged()

        merged_quotes = []

        for fq in full_book_quotes:
            chapter = self._find_chapter_for_token(
                fq.get("start_token", 0), chapter_boundaries
            )

            chapter_speaker = None
            chapter_confidence = 0.0
            chapter_mention = None

            if chapter and chapter in chapter_quotes:
                chapter_quote = self._find_matching_chapter_quote(
                    fq, chapter_quotes[chapter]
                )
                if chapter_quote:
                    chapter_speaker = chapter_quote.get("speaker_id")
                    chapter_confidence = float(chapter_quote.get("confidence", 0.0))
                    chapter_mention = chapter_quote.get("mention")

            full_book_speaker = fq.get("speaker_id")
            full_book_confidence = float(fq.get("confidence", 0.0))
            full_book_mention = fq.get("mention")

            speaker_agreement = full_book_speaker == chapter_speaker

            quote_type = self._classify_quote_type(fq)

            merged = MergedQuote(
                quote_id=fq.get("quote_id", f"q_{len(merged_quotes)}"),
                text=fq.get("quote_text", ""),
                start_token=int(fq.get("start_token", 0)),
                end_token=int(fq.get("end_token", 0)),
                chapter=chapter,
                full_book_speaker=full_book_speaker,
                full_book_confidence=full_book_confidence,
                full_book_mention=full_book_mention,
                chapter_speaker=chapter_speaker,
                chapter_confidence=chapter_confidence,
                chapter_mention=chapter_mention,
                speaker_agreement=speaker_agreement,
                quote_type=quote_type,
                context_paragraphs=None,
                context_chapter=None,
            )

            merged_quotes.append(merged)

        merged_quotes.sort(key=lambda x: x.start_token)

        for i, q in enumerate(merged_quotes):
            q.quote_id = f"q_{i:04d}"

        self._save_merged(merged_quotes)

        logger.info(f"Merged {len(merged_quotes)} quotes")
        return merged_quotes

    def merge_from_chapters(
        self,
        chapter_quotes: Dict[int, List[Dict]],
        chapter_chars: Dict[int, Dict],
        text: str,
        chapter_boundaries: Dict[int, tuple],
        force: bool = False,
    ) -> List[MergedQuote]:
        """Merge quotes using only chapter-level results (no full-book processing).

        Used when the text is too large for full-book BookNLP processing.

        Args:
            chapter_quotes: Quotes organized by chapter number
            chapter_chars: Character info organized by chapter
            text: Full book text
            chapter_boundaries: {chapter_num: (start_token, end_token)}
            force: Force remerging even if output exists

        Returns:
            List of MergedQuote objects
        """
        if self.merged_file.exists() and not force:
            logger.info("Loading existing merged quotes")
            return self._load_merged()

        merged_quotes = []

        for chapter_num in sorted(chapter_quotes.keys()):
            offset = chapter_boundaries.get(chapter_num, (0, 0))[0]

            for cq in chapter_quotes[chapter_num]:
                quote_type = self._classify_quote_type(cq)

                merged = MergedQuote(
                    quote_id=f"q_{len(merged_quotes)}",
                    text=cq.get("quote_text", ""),
                    start_token=int(cq.get("start_token", 0)) + offset,
                    end_token=int(cq.get("end_token", 0)) + offset,
                    chapter=chapter_num,
                    full_book_speaker=None,
                    full_book_confidence=0.0,
                    full_book_mention=None,
                    chapter_speaker=cq.get("speaker_id"),
                    chapter_confidence=float(cq.get("confidence", 0.0)),
                    chapter_mention=cq.get("mention"),
                    speaker_agreement=False,
                    quote_type=quote_type,
                    context_paragraphs=None,
                    context_chapter=None,
                )
                merged_quotes.append(merged)

        merged_quotes.sort(key=lambda x: x.start_token)

        for i, q in enumerate(merged_quotes):
            q.quote_id = f"q_{i:04d}"

        self._save_merged(merged_quotes)

        logger.info(f"Merged {len(merged_quotes)} quotes (chapter-only mode)")
        return merged_quotes

    def _find_chapter_for_token(
        self, token: int, boundaries: Dict[int, tuple]
    ) -> Optional[int]:
        """Find which chapter a token belongs to.

        Args:
            token: Token number in full book
            boundaries: {chapter_num: (start_token, end_token)}

        Returns:
            Chapter number or None
        """
        for ch, (start, end) in boundaries.items():
            if start <= token <= end:
                return ch
        return None

    def _find_matching_chapter_quote(
        self, full_quote: Dict, chapter_quotes: List[Dict]
    ) -> Optional[Dict]:
        """Find the matching quote in chapter results.

        Args:
            full_quote: Quote from full book processing
            chapter_quotes: Quotes from chapter processing

        Returns:
            Matching chapter quote or None
        """
        fq_text = full_quote.get("quote_text", "").lower().strip()

        if not fq_text:
            return None

        for cq in chapter_quotes:
            cq_text = cq.get("quote_text", "").lower().strip()
            if cq_text == fq_text or fq_text in cq_text or cq_text in fq_text:
                return cq

        return None

    def _classify_quote_type(self, quote: Dict) -> str:
        """Classify the quote type (explicit, anaphoric, implicit).

        Args:
            quote: Quote dictionary

        Returns:
            Quote type string
        """
        mention = quote.get("mention", "")

        if mention and mention.strip():
            return "explicit"

        return "implicit"

    def _load_merged(self) -> List[MergedQuote]:
        """Load merged quotes from file.

        Returns:
            List of MergedQuote objects
        """
        with open(self.merged_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        return [MergedQuote(**q) for q in data]

    def _save_merged(self, quotes: List[MergedQuote]):
        """Save merged quotes to file.

        Args:
            quotes: List of MergedQuote objects
        """
        data = [asdict(q) for q in quotes]

        with open(self.merged_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.debug(f"Saved {len(quotes)} merged quotes to {self.merged_file}")

    def add_context(
        self, quotes: List[MergedQuote], text: str, paragraph_count: int = 3
    ):
        """Add context to quotes.

        Args:
            quotes: List of merged quotes
            text: Full book text
            paragraph_count: Number of paragraphs before/after
        """
        paragraphs = text.split("\n\n")

        for quote in quotes:
            token = quote.start_token

            para_idx = self._find_paragraph_index(paragraphs, token, text)

            if para_idx is not None:
                start_p = max(0, para_idx - paragraph_count)
                end_p = min(len(paragraphs), para_idx + paragraph_count + 1)

                context = "\n\n".join(paragraphs[start_p:end_p])
                quote.context_paragraphs = context

            if quote.chapter is not None:
                chapter_dir = self.chapters_dir / f"chapter_{quote.chapter:03d}"
                chapter_text_file = chapter_dir / f"chapter_{quote.chapter:03d}.txt"
                if chapter_text_file.exists():
                    with open(chapter_text_file, "r", encoding="utf-8") as f:
                        quote.context_chapter = f.read()

    def _find_paragraph_index(
        self, paragraphs: List[str], token: int, text: str
    ) -> Optional[int]:
        """Find which paragraph contains a token.

        Args:
            paragraphs: List of paragraph texts
            token: Token number
            text: Full text

        Returns:
            Paragraph index or None
        """
        char_pos = 0
        current_token = 0

        for idx, para in enumerate(paragraphs):
            para_start = text.find(para)
            if para_start == -1:
                continue

            tokens_in_para = len(para.split())

            if current_token <= token < current_token + tokens_in_para:
                return idx

            current_token += tokens_in_para

        return None

    def get_character_map(self, merged_quotes: List[MergedQuote]) -> Dict[str, Any]:
        """Build a comprehensive character map from all speakers.

        Args:
            merged_quotes: List of merged quotes

        Returns:
            Dictionary of character_id -> character info
        """
        characters = {}

        for quote in merged_quotes:
            for speaker_key in ["full_book_speaker", "chapter_speaker"]:
                speaker = getattr(quote, speaker_key.replace("_speaker", "_speaker"))
                if speaker and speaker != "None":
                    if speaker not in characters:
                        characters[speaker] = {
                            "id": speaker,
                            "aliases": [speaker.replace("-", " ").replace("_", " ")],
                            "quote_count": 0,
                        }
                    characters[speaker]["quote_count"] += 1

        return characters
