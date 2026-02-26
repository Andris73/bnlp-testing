"""Output formatters for different export formats."""

import json
import csv
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import asdict

from .llm_attributor import AttributionResult

logger = logging.getLogger(__name__)


class OutputFormatter:
    """Format and export processing results."""

    def __init__(self, workspace_dir: Path):
        """Initialize the output formatter.

        Args:
            workspace_dir: Workspace directory
        """
        self.workspace_dir = workspace_dir
        self.results: List[AttributionResult] = []

    def set_results(self, results: List[AttributionResult]):
        """Set the results to export.

        Args:
            results: List of AttributionResult objects
        """
        self.results = results

    def export(self, output_path: Path, format: str = "json") -> bool:
        """Export results to a file.

        Args:
            output_path: Path to save the output
            format: Export format ('json', 'csv', 'tsv')

        Returns:
            True if successful
        """
        try:
            if format == "json":
                return self._export_json(output_path)
            elif format == "csv":
                return self._export_csv(output_path)
            elif format == "tsv":
                return self._export_tsv(output_path)
            else:
                logger.error(f"Unknown format: {format}")
                return False
        except Exception as e:
            logger.error(f"Export failed: {e}")
            return False

    def _export_json(self, output_path: Path) -> bool:
        """Export to JSON format.

        Args:
            output_path: Path to save

        Returns:
            True if successful
        """
        data = {
            "summary": self._get_summary(),
            "quotes": [asdict(r) for r in self.results],
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Exported JSON to {output_path}")
        return True

    def _export_csv(self, output_path: Path) -> bool:
        """Export to CSV format.

        Args:
            output_path: Path to save

        Returns:
            True if successful
        """
        fieldnames = [
            "quote_id",
            "chapter",
            "start_token",
            "end_token",
            "text",
            "speaker_id",
            "speaker_name",
            "booknlp_speaker",
            "booknlp_confidence",
            "llm_confidence",
            "llm_pass",
            "needs_review",
        ]

        with open(output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for r in self.results:
                speaker_name = self._extract_speaker_name(r.llm_speaker_id)
                writer.writerow(
                    {
                        "quote_id": r.quote_id,
                        "chapter": r.chapter or "",
                        "start_token": r.start_token,
                        "end_token": r.end_token,
                        "text": r.text,
                        "speaker_id": r.llm_speaker_id,
                        "speaker_name": speaker_name,
                        "booknlp_speaker": r.booknlp_speaker or "",
                        "booknlp_confidence": r.booknlp_confidence,
                        "llm_confidence": r.llm_confidence,
                        "llm_pass": r.llm_pass,
                        "needs_review": r.needs_review,
                    }
                )

        logger.info(f"Exported CSV to {output_path}")
        return True

    def _export_tsv(self, output_path: Path) -> bool:
        """Export to TSV format.

        Args:
            output_path: Path to save

        Returns:
            True if successful
        """
        fieldnames = [
            "quote_id",
            "chapter",
            "start_token",
            "end_token",
            "text",
            "speaker_id",
            "speaker_name",
            "booknlp_speaker",
            "booknlp_confidence",
            "llm_confidence",
            "llm_pass",
            "needs_review",
        ]

        with open(output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()

            for r in self.results:
                speaker_name = self._extract_speaker_name(r.llm_speaker_id)
                writer.writerow(
                    {
                        "quote_id": r.quote_id,
                        "chapter": r.chapter or "",
                        "start_token": r.start_token,
                        "end_token": r.end_token,
                        "text": r.text,
                        "speaker_id": r.llm_speaker_id,
                        "speaker_name": speaker_name,
                        "booknlp_speaker": r.booknlp_speaker or "",
                        "booknlp_confidence": r.booknlp_confidence,
                        "llm_confidence": r.llm_confidence,
                        "llm_pass": r.llm_pass,
                        "needs_review": r.needs_review,
                    }
                )

        logger.info(f"Exported TSV to {output_path}")
        return True

    def _extract_speaker_name(self, speaker_id: str) -> str:
        """Extract human-readable name from speaker ID.

        Args:
            speaker_id: Speaker ID (e.g., "Elizabeth_Bennet-0")

        Returns:
            Human-readable name (e.g., "Elizabeth Bennet")
        """
        speaker_id = str(speaker_id)
        if speaker_id in ["NARRATOR-0", "UNKNOWN-0", "ERROR-0"]:
            return speaker_id.replace("-0", "")

        name = speaker_id.split("-")[0] if "-" in speaker_id else speaker_id
        name = name.replace("_", " ")

        return name

    def _get_summary(self) -> Dict[str, Any]:
        """Get summary statistics.

        Returns:
            Summary dict
        """
        if not self.results:
            return {}

        total = len(self.results)
        review_count = sum(1 for r in self.results if r.needs_review)
        second_pass = sum(1 for r in self.results if r.llm_pass == 2)

        agreement = sum(
            1
            for r in self.results
            if r.booknlp_speaker and r.llm_speaker_id == r.booknlp_speaker
        )

        speakers = {}
        for r in self.results:
            speaker = r.llm_speaker_id
            speakers[speaker] = speakers.get(speaker, 0) + 1

        top_speakers = sorted(speakers.items(), key=lambda x: x[1], reverse=True)[:10]

        chapters = {}
        for r in self.results:
            ch = r.chapter
            if ch:
                chapters[ch] = chapters.get(ch, 0) + 1

        return {
            "total_quotes": total,
            "quotes_needing_review": review_count,
            "quotes_second_pass": second_pass,
            "llm_agrees_with_booknlp": agreement,
            "agreement_rate": f"{agreement / total * 100:.1f}%",
            "top_speakers": top_speakers,
            "quotes_by_chapter": chapters,
        }

    def export_screenplay_format(self, output_path: Path) -> bool:
        """Export in screenplay format.

        Args:
            output_path: Path to save

        Returns:
            True if successful
        """
        lines = []

        current_chapter = None

        for r in self.results:
            if r.chapter != current_chapter:
                current_chapter = r.chapter
                lines.append(f"\n{'=' * 50}")
                lines.append(f"CHAPTER {current_chapter}")
                lines.append(f"{'=' * 50}\n")

            speaker_name = self._extract_speaker_name(r.llm_speaker_id)

            if r.needs_review:
                lines.append(f"[REVIEW NEEDED: {r.quote_id}]")

            lines.append(f"{speaker_name.upper()}")
            lines.append(f"{r.text}")
            lines.append("")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        logger.info(f"Exported screenplay format to {output_path}")
        return True

    def export_audio_format(self, output_path: Path) -> bool:
        """Export in audio recording format (simple).

        Args:
            output_path: Path to save

        Returns:
            True if successful
        """
        data = []

        for r in self.results:
            speaker_name = self._extract_speaker_name(r.llm_speaker_id)

            data.append(
                {
                    "chapter": r.chapter or 0,
                    "speaker": speaker_name,
                    "speaker_id": r.llm_speaker_id,
                    "text": r.text,
                    "start_token": r.start_token,
                    "end_token": r.end_token,
                    "needs_review": r.needs_review,
                }
            )

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Exported audio format to {output_path}")
        return True
