"""EPUB to TXT conversion using Calibre's ebook-convert."""

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class EPUBConverter:
    """Convert EPUB files to TXT using Calibre's ebook-convert."""

    def __init__(self, workspace_dir: Path):
        """Initialize the converter.

        Args:
            workspace_dir: Directory to store the converted file
        """
        self.workspace_dir = workspace_dir
        self.output_file = workspace_dir / "converted.txt"

    def convert(self, input_epub: Path, force: bool = False) -> Tuple[bool, str]:
        """Convert EPUB to TXT.

        Args:
            input_epub: Path to the input EPUB file
            force: Force reconversion even if output exists

        Returns:
            Tuple of (success, message)
        """
        if not input_epub.exists():
            return False, f"Input file not found: {input_epub}"

        if not input_epub.suffix.lower() == ".epub":
            return False, f"Input file is not an EPUB: {input_epub}"

        if self.output_file.exists() and not force:
            logger.info(f"Using existing converted file: {self.output_file}")
            return True, f"Using existing converted file"

        try:
            result = self._run_ebook_convert(input_epub, self.output_file)
            return result
        except Exception as e:
            logger.error(f"Conversion failed: {e}")
            return False, str(e)

    def _run_ebook_convert(
        self, input_file: Path, output_file: Path
    ) -> Tuple[bool, str]:
        """Run Calibre's ebook-convert command.

        Args:
            input_file: Input EPUB path
            output_file: Output TXT path

        Returns:
            Tuple of (success, message)
        """
        cmd = [
            "ebook-convert",
            str(input_file),
            str(output_file),
            "--input-encoding=utf-8",
            "--txt-output-encoding=utf-8",
            "--newline=unix",
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

            if result.returncode == 0:
                logger.info(f"Successfully converted {input_file} to {output_file}")
                return True, f"Successfully converted to {output_file}"
            else:
                error_msg = result.stderr or result.stdout
                logger.error(f"ebook-convert failed: {error_msg}")
                return False, f"Conversion failed: {error_msg}"

        except FileNotFoundError:
            return (
                False,
                "ebook-convert not found. Please install Calibre and add it to PATH.",
            )
        except subprocess.TimeoutExpired:
            return False, "Conversion timed out"
        except Exception as e:
            return False, f"Conversion error: {str(e)}"

    def copy_original(self, input_epub: Path) -> Path:
        """Copy the original EPUB to the workspace.

        Args:
            input_epub: Path to the input EPUB file

        Returns:
            Path to the copied file
        """
        dest = self.workspace_dir / "original.epub"
        shutil.copy2(input_epub, dest)
        logger.info(f"Copied original to {dest}")
        return dest

    def get_converted_text(self) -> Optional[str]:
        """Read the converted text file.

        Returns:
            The text content or None if file doesn't exist
        """
        if self.output_file.exists():
            with open(self.output_file, "r", encoding="utf-8") as f:
                return f.read()
        return None

    @staticmethod
    def check_ebook_convert_available() -> Tuple[bool, str]:
        """Check if ebook-convert is available.

        Returns:
            Tuple of (available, message)
        """
        try:
            result = subprocess.run(
                ["ebook-convert", "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                version = result.stdout.split("\n")[0] if result.stdout else "Unknown"
                return True, version
            return False, "ebook-convert returned non-zero"
        except FileNotFoundError:
            return False, "ebook-convert not found. Please install Calibre."
        except Exception as e:
            return False, f"Error checking ebook-convert: {str(e)}"
