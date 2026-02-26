"""LLM prompt template loader."""

import os
from pathlib import Path
from typing import Dict, Optional


class PromptLoader:
    """Load and manage LLM prompt templates."""

    def __init__(self, prompts_dir: Optional[Path] = None):
        """Initialize the prompt loader.

        Args:
            prompts_dir: Directory containing prompt templates.
                        Defaults to src/llm_prompts
        """
        if prompts_dir is None:
            prompts_dir = Path(__file__).parent / "llm_prompts"

        self.prompts_dir = prompts_dir
        self._system_prompt: Optional[str] = None
        self._first_pass_template: Optional[str] = None
        self._second_pass_template: Optional[str] = None

    def load(self):
        """Load all prompt templates."""
        self._system_prompt = self._load_prompt("system.txt")
        self._first_pass_template = self._load_prompt("first_pass.txt")
        self._second_pass_template = self._load_prompt("second_pass.txt")

    def _load_prompt(self, filename: str) -> str:
        """Load a prompt template from file.

        Args:
            filename: Name of the prompt file

        Returns:
            Prompt content
        """
        filepath = self.prompts_dir / filename

        if not filepath.exists():
            raise FileNotFoundError(f"Prompt file not found: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()

    @property
    def system_prompt(self) -> str:
        """Get the system prompt."""
        if self._system_prompt is None:
            self.load()
        return self._system_prompt

    def get_first_pass_prompt(self, **kwargs) -> str:
        """Get the first pass prompt with filled placeholders.

        Args:
            **kwargs: Values to fill in the template

        Returns:
            Formatted prompt
        """
        if self._first_pass_template is None:
            self.load()

        return self._format_prompt(self._first_pass_template, **kwargs)

    def get_second_pass_prompt(self, **kwargs) -> str:
        """Get the second pass prompt with filled placeholders.

        Args:
            **kwargs: Values to fill in the template

        Returns:
            Formatted prompt
        """
        if self._second_pass_template is None:
            self.load()

        return self._format_prompt(self._second_pass_template, **kwargs)

    def _format_prompt(self, template: str, **kwargs) -> str:
        """Format a prompt template with values.

        {{ and }} in templates are treated as escaped literal braces (Python
        convention) and are converted to { } in the final output.

        Args:
            template: Prompt template string
            **kwargs: Values to fill

        Returns:
            Formatted prompt
        """
        prompt = template

        for key, value in kwargs.items():
            placeholder = "{" + key + "}"
            prompt = prompt.replace(placeholder, str(value))

        # Strip escaped braces before checking for unfilled placeholders
        # so {{ }} JSON examples in the template don't false-positive
        check_prompt = prompt.replace("{{", "").replace("}}", "")
        remaining = [p.split("}")[0] for p in check_prompt.split("{")[1:]]

        if remaining:
            raise ValueError(f"Unfilled placeholders: {remaining}")

        # Convert {{ }} to literal { } for the final prompt sent to the LLM
        return prompt.replace("{{", "{").replace("}}", "}")

    def reload(self):
        """Reload prompts from disk (useful after editing prompt files)."""
        self._system_prompt = None
        self._first_pass_template = None
        self._second_pass_template = None
        self.load()
