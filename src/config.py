"""Configuration loader for the BookNLP pipeline."""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional


class Config:
    """Configuration manager for the pipeline."""

    _instance: Optional["Config"] = None
    _config: Dict[str, Any] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not self._config:
            self._load_default_config()

    def _load_default_config(self):
        """Load default configuration from config.yaml."""
        config_path = Path(__file__).parent.parent / "config" / "config.yaml"

        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                self._config = yaml.safe_load(f)
        else:
            self._config = self._get_defaults()

    def _get_defaults(self) -> Dict[str, Any]:
        """Return default configuration."""
        return {
            "llm": {
                "default_url": "http://mtp-2:11434",
                "default_model": "qwen3:32b",
                "fallback_url": "http://mtp-3:11434",
                "fallback_model": "qwen3:8b",
                "timeout": 120,
                "retry_attempts": 3,
            },
            "processing": {
                "context_mode": "paragraph",
                "paragraph_count": 3,
                "chunk_size": 4000,
                "chunk_overlap": 500,
                "include_narrator": False,
            },
            "booknlp": {
                "model": "big",
                "pipeline": "entity,quote,supersense,event,coref",
                "max_text_length": 9500000,
            },
            "output": {"default_format": "json"},
            "workspace": {"default_dir": "workspaces"},
            "logging": {"level": "INFO", "progress_update_interval": 10},
        }

    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value using dot notation."""
        keys = key.split(".")
        value = self._config

        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default

        return value

    def set(self, key: str, value: Any):
        """Set a configuration value using dot notation."""
        keys = key.split(".")
        config = self._config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def update(self, updates: Dict[str, Any]):
        """Update multiple configuration values."""

        def deep_update(d, u):
            for k, v in u.items():
                if isinstance(v, dict) and k in d and isinstance(d[k], dict):
                    deep_update(d[k], v)
                else:
                    d[k] = v

        deep_update(self._config, updates)

    @property
    def all(self) -> Dict[str, Any]:
        """Return all configuration."""
        return self._config.copy()


def get_config() -> Config:
    """Get the global configuration instance."""
    return Config()
