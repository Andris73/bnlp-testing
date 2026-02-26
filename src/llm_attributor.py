"""LLM-based speaker attribution using Ollama."""

import json
import logging
import requests
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
from threading import Lock

from .llm_prompts_loader import PromptLoader
from .quote_merger import MergedQuote

logger = logging.getLogger(__name__)


@dataclass
class LLMAttribution:
    """Result of LLM speaker attribution."""

    quote_id: str
    llm_speaker_id: str
    llm_reasoning: str
    llm_confidence: float
    llm_pass: int  # 1 or 2
    timestamp: str


@dataclass
class AttributionResult:
    """Complete attribution result for a quote."""

    quote_id: str
    text: str
    start_token: int
    end_token: int
    chapter: Optional[int]

    booknlp_speaker: Optional[str]
    booknlp_confidence: float

    llm_speaker_id: str
    llm_reasoning: str
    llm_confidence: float
    llm_pass: int

    needs_review: bool
    review_reason: Optional[str] = None


class LLMAttributor:
    """Perform speaker attribution using LLM (Ollama)."""

    def __init__(
        self,
        workspace_dir: Path,
        llm_url: str,
        model: str,
        context_mode: str = "paragraph",
        paragraph_count: int = 3,
        include_narrator: bool = False,
    ):
        """Initialize the LLM attributor.

        Args:
            workspace_dir: Workspace directory
            llm_url: Ollama server URL
            model: Model name to use
            context_mode: "paragraph", "chapter", or "chunk"
            paragraph_count: Number of paragraphs for context
            include_narrator: Whether to include narrator character
        """
        self.workspace_dir = workspace_dir
        self.llm_url = llm_url
        self.model = model
        self.context_mode = context_mode
        self.paragraph_count = paragraph_count
        self.include_narrator = include_narrator

        self.prompt_loader = PromptLoader()
        self.prompt_loader.load()

        self.results_file = workspace_dir / "llm_results.json"
        self.manual_review_file = workspace_dir / "manual_review.json"
        self.debug_log_file = workspace_dir / "llm_debug.jsonl"

        self.results: List[AttributionResult] = []
        self._debug_lock = Lock()

    def attribute_all(
        self,
        quotes: List[MergedQuote],
        characters: Dict[str, Any],
        text: str,
        chapters: Dict[int, str],
        progress_callback: Optional[callable] = None,
    ) -> List[AttributionResult]:
        """Attribute speakers for all quotes using LLM.

        Args:
            quotes: List of merged quotes
            characters: Character information from BookNLP
            text: Full book text
            chapters: {chapter_num: chapter_text}
            progress_callback: Optional callback(current, total)

        Returns:
            List of AttributionResult objects
        """
        if self.results_file.exists():
            logger.info("Loading existing LLM results")
            return self._load_results()

        results = []

        for i, quote in enumerate(quotes):
            if progress_callback:
                progress_callback(i + 1, len(quotes))

            try:
                result = self._attribute_single_quote(quote, characters, text, chapters)
                results.append(result)
            except Exception as e:
                logger.error(f"Error attributing quote {quote.quote_id}: {e}")
                results.append(self._create_error_result(quote, str(e)))

        self.results = results
        self._save_results()

        return results

    def _attribute_single_quote(
        self,
        quote: MergedQuote,
        characters: Dict[str, Any],
        text: str,
        chapters: Dict[int, str],
    ) -> AttributionResult:
        """Attribute a single quote.

        Args:
            quote: Quote to attribute
            characters: Character information
            text: Full text
            chapters: Chapter texts

        Returns:
            AttributionResult
        """
        char_list = self._format_character_list(characters)

        context = self._get_context(quote, text, chapters)

        booknlp_speaker = quote.full_book_speaker or quote.chapter_speaker
        booknlp_conf = quote.full_book_confidence or quote.chapter_confidence

        first_pass_result = self._first_pass(
            quote=quote,
            char_list=char_list,
            context=context,
            booknlp_speaker=booknlp_speaker,
            booknlp_confidence=booknlp_conf,
            quote_type=quote.quote_type,
        )

        if first_pass_result["speaker_id"] == booknlp_speaker:
            return AttributionResult(
                quote_id=quote.quote_id,
                text=quote.text,
                start_token=quote.start_token,
                end_token=quote.end_token,
                chapter=quote.chapter,
                booknlp_speaker=booknlp_speaker,
                booknlp_confidence=booknlp_conf,
                llm_speaker_id=first_pass_result["speaker_id"],
                llm_reasoning=first_pass_result["reasoning"],
                llm_confidence=first_pass_result["confidence"],
                llm_pass=1,
                needs_review=False,
            )

        second_pass_result = self._second_pass(
            quote=quote,
            char_list=char_list,
            extended_context=chapters.get(quote.chapter, text)
            if quote.chapter
            else text,
            first_speaker=first_pass_result["speaker_id"],
            booknlp_speaker=booknlp_speaker,
            booknlp_confidence=booknlp_conf,
            quote_type=quote.quote_type,
            disagreement_reason="Speaker differs from BookNLP",
        )

        needs_review = second_pass_result["confidence"] < 0.7
        review_reason = "Low confidence" if needs_review else None

        return AttributionResult(
            quote_id=quote.quote_id,
            text=quote.text,
            start_token=quote.start_token,
            end_token=quote.end_token,
            chapter=quote.chapter,
            booknlp_speaker=booknlp_speaker,
            booknlp_confidence=booknlp_conf,
            llm_speaker_id=second_pass_result["speaker_id"],
            llm_reasoning=second_pass_result["reasoning"],
            llm_confidence=second_pass_result["confidence"],
            llm_pass=2,
            needs_review=needs_review,
            review_reason=review_reason,
        )

    def _first_pass(
        self,
        quote: MergedQuote,
        char_list: str,
        context: str,
        booknlp_speaker: Optional[str],
        booknlp_confidence: float,
        quote_type: str,
    ) -> Dict[str, Any]:
        """First pass attribution.

        Args:
            quote: Quote to attribute
            char_list: Formatted character list
            context: Context text
            booknlp_speaker: BookNLP's attribution
            booknlp_confidence: BookNLP's confidence
            quote_type: Quote type

        Returns:
            Attribution dict
        """
        prompt = self.prompt_loader.get_first_pass_prompt(
            character_list=char_list,
            quote_text=quote.text,
            context=context,
            booknlp_speaker=booknlp_speaker or "None",
            booknlp_confidence=f"{booknlp_confidence:.2f}",
            quote_type=quote_type,
        )

        result = self._call_llm(prompt)
        self._write_debug_entry(
            quote_id=quote.quote_id,
            pass_num=1,
            prompt=prompt,
            raw_response=result.get("_raw", ""),
            parsed=result,
        )
        return result

    def _second_pass(
        self,
        quote: MergedQuote,
        char_list: str,
        extended_context: str,
        first_speaker: str,
        booknlp_speaker: Optional[str],
        booknlp_confidence: float,
        quote_type: str,
        disagreement_reason: str,
    ) -> Dict[str, Any]:
        """Second pass with extended context.

        Args:
            quote: Quote to attribute
            char_list: Formatted character list
            extended_context: Full chapter context
            first_speaker: First pass result
            booknlp_speaker: BookNLP's attribution
            booknlp_confidence: BookNLP's confidence
            quote_type: Quote type
            disagreement_reason: Why second pass was triggered

        Returns:
            Attribution dict
        """
        prompt = self.prompt_loader.get_second_pass_prompt(
            character_list=char_list,
            quote_text=quote.text,
            extended_context=extended_context[:8000],  # Limit context size
            first_speaker=first_speaker,
            booknlp_speaker=booknlp_speaker or "None",
            booknlp_confidence=f"{booknlp_confidence:.2f}",
            quote_type=quote_type,
            disagreement_reason=disagreement_reason,
        )

        result = self._call_llm(prompt)
        self._write_debug_entry(
            quote_id=quote.quote_id,
            pass_num=2,
            prompt=prompt,
            raw_response=result.get("_raw", ""),
            parsed=result,
        )
        return result

    def _call_llm(self, prompt: str) -> Dict[str, Any]:
        """Call the LLM with a prompt.

        Args:
            prompt: The prompt to send

        Returns:
            Parsed LLM response
        """
        url = f"{self.llm_url}/api/generate"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
        }

        try:
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()

            result = response.json()
            content = result.get("response", "")

            parsed = self._parse_response(content)
            parsed["_raw"] = content
            return parsed

        except requests.exceptions.RequestException as e:
            logger.error(f"LLM request failed: {e}")
            return {
                "speaker_id": "ERROR-0",
                "reasoning": f"LLM request failed: {e}",
                "confidence": 0.0,
                "_raw": "",
            }

    def _write_debug_entry(
        self,
        quote_id: str,
        pass_num: int,
        prompt: str,
        raw_response: str,
        parsed: Dict[str, Any],
    ):
        """Append a debug entry to the JSONL log.

        Args:
            quote_id: Quote being attributed
            pass_num: 1 or 2
            prompt: Full prompt sent to the LLM
            raw_response: Raw text response from the LLM
            parsed: Parsed result dict
        """
        entry = {
            "timestamp": datetime.now().isoformat(),
            "quote_id": quote_id,
            "pass": pass_num,
            "prompt": prompt,
            "raw_response": raw_response,
            "parsed": {k: v for k, v in parsed.items() if k != "_raw"},
        }
        with self._debug_lock:
            with open(self.debug_log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

    def _parse_response(self, content: str) -> Dict[str, Any]:
        """Parse LLM JSON response.

        Args:
            content: LLM response text

        Returns:
            Parsed dict
        """
        try:
            data = json.loads(content)
            return {
                "speaker_id": str(data.get("speaker_id", "UNKNOWN-0")),
                "reasoning": str(data.get("reasoning", "")),
                "confidence": float(data.get("confidence", 0.5)),
            }
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse LLM response as JSON: {content[:200]}")

            speaker_match = (
                content.split('"speaker_id"')[1].split('"')[1]
                if '"speaker_id"' in content
                else "UNKNOWN-0"
            )

            return {
                "speaker_id": str(speaker_match),
                "reasoning": content[:500],
                "confidence": 0.5,
                "parse_error": True,
            }

    def _format_character_list(self, characters: Dict[str, Any]) -> str:
        """Format character list for prompt.

        Args:
            characters: Character information

        Returns:
            Formatted character list
        """
        lines = []

        for char_id, char_info in characters.items():
            names = char_info.get("names", [char_id])
            names_str = ", ".join(names[:5])

            gender = char_info.get("referentialGender", "unknown")
            count = char_info.get("quote_count", 0)

            lines.append(f"- {char_id}: {names_str} ({gender}, {count} quotes)")

        if not lines:
            return "No characters detected yet."

        return "\n".join(lines)

    def _get_context(
        self, quote: MergedQuote, text: str, chapters: Dict[int, str]
    ) -> str:
        """Get context for a quote.

        Args:
            quote: Quote to get context for
            text: Full text
            chapters: Chapter texts

        Returns:
            Context text
        """
        if self.context_mode == "chapter":
            return chapters.get(quote.chapter, text)[:4000]

        if self.context_mode == "paragraph":
            paragraphs = text.split("\n\n")

            quote_pos = quote.start_token
            total_tokens = sum(len(p.split()) for p in paragraphs)

            if total_tokens == 0:
                return ""

            para_idx = (
                int(quote_pos / (total_tokens / len(paragraphs))) if paragraphs else 0
            )

            start_p = max(0, para_idx - self.paragraph_count)
            end_p = min(len(paragraphs), para_idx + self.paragraph_count + 1)

            return "\n\n".join(paragraphs[start_p:end_p])

        return text[max(0, quote.start_token - 500) : quote.end_token + 500]

    def _create_error_result(self, quote: MergedQuote, error: str) -> AttributionResult:
        """Create an error result.

        Args:
            quote: The quote
            error: Error message

        Returns:
            AttributionResult with error info
        """
        return AttributionResult(
            quote_id=quote.quote_id,
            text=quote.text,
            start_token=quote.start_token,
            end_token=quote.end_token,
            chapter=quote.chapter,
            booknlp_speaker=quote.full_book_speaker,
            booknlp_confidence=quote.full_book_confidence,
            llm_speaker_id="ERROR-0",
            llm_reasoning=f"Processing error: {error}",
            llm_confidence=0.0,
            llm_pass=0,
            needs_review=True,
            review_reason="Processing error",
        )

    def _save_results(self):
        """Save results to file."""
        data = [asdict(r) for r in self.results]

        with open(self.results_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        review_quotes = [r for r in self.results if r.needs_review]

        if review_quotes:
            review_data = []
            for r in review_quotes:
                review_data.append(
                    {
                        "quote_id": r.quote_id,
                        "text": r.text,
                        "chapter": r.chapter,
                        "current_speaker": r.llm_speaker_id,
                        "reasoning": r.llm_reasoning,
                        "review_reason": r.review_reason,
                        "corrected_speaker": "",
                    }
                )

            with open(self.manual_review_file, "w", encoding="utf-8") as f:
                json.dump(review_data, f, indent=2)

            logger.info(f"Saved {len(review_quotes)} quotes for manual review")

    def _load_results(self) -> List[AttributionResult]:
        """Load existing results.

        Returns:
            List of AttributionResult
        """
        with open(self.results_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.results = [AttributionResult(**r) for r in data]
        return self.results

    def apply_manual_review(self) -> List[AttributionResult]:
        """Apply manual review corrections.

        Returns:
            Updated results
        """
        if not self.manual_review_file.exists():
            return self.results

        with open(self.manual_review_file, "r", encoding="utf-8") as f:
            review_data = json.load(f)

        corrections = {
            r["quote_id"]: r["corrected_speaker"]
            for r in review_data
            if r.get("corrected_speaker")
        }

        for result in self.results:
            if result.quote_id in corrections and corrections[result.quote_id]:
                result.llm_speaker_id = corrections[result.quote_id]
                result.needs_review = False
                result.review_reason = None

        self._save_results()

        return self.results

    def get_stats(self) -> Dict[str, Any]:
        """Get processing statistics.

        Returns:
            Statistics dict
        """
        if not self.results:
            return {}

        total = len(self.results)
        review_count = sum(1 for r in self.results if r.needs_review)
        second_pass_count = sum(1 for r in self.results if r.llm_pass == 2)

        agreement_count = sum(
            1 for r in self.results if r.llm_speaker_id == r.booknlp_speaker
        )

        return {
            "total_quotes": total,
            "needs_review": review_count,
            "second_pass_count": second_pass_count,
            "llm_agrees_with_booknlp": agreement_count,
            "agreement_rate": agreement_count / total if total > 0 else 0,
        }
