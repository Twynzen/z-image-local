"""
utils/preset_manager.py - Configuration preset management

Presets store generation parameters that can be saved, loaded, and shared.
Default presets cannot be deleted but can be overridden.
"""
import os
import json
from typing import Dict, Any, Optional, List
from datetime import datetime

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import BASE_DIR, DEFAULT_PRESETS


PRESETS_FILE = os.path.join(BASE_DIR, "presets.json")


class PresetManager:
    """Preset configuration manager"""

    def __init__(self):
        self.presets: Dict[str, Dict[str, Any]] = {}
        self._load_presets()

    def _load_presets(self):
        """Load presets from file"""
        # Load defaults first
        self.presets = DEFAULT_PRESETS.copy()

        # Load saved presets (override defaults if same name)
        if os.path.exists(PRESETS_FILE):
            try:
                with open(PRESETS_FILE, 'r') as f:
                    saved_presets = json.load(f)
                    self.presets.update(saved_presets)
            except Exception:
                pass

    def _save_presets(self):
        """Save presets to file"""
        # Only save non-default presets
        custom_presets = {
            k: v for k, v in self.presets.items()
            if k not in DEFAULT_PRESETS
        }

        with open(PRESETS_FILE, 'w') as f:
            json.dump(custom_presets, f, indent=2)

    def get_preset_names(self) -> List[str]:
        """Get names of all presets

        Returns:
            List of preset names
        """
        return list(self.presets.keys())

    def get_preset(self, name: str) -> Optional[Dict[str, Any]]:
        """Get a preset by name

        Args:
            name: Preset name

        Returns:
            Preset dict or None if not found
        """
        return self.presets.get(name)

    def save_preset(
        self,
        name: str,
        steps: int,
        cfg: float,
        sampler: str,
        scheduler: str,
        width: int,
        height: int,
    ) -> bool:
        """Save a new preset

        Args:
            name: Preset name
            steps: Number of steps
            cfg: Guidance scale
            sampler: Sampler name
            scheduler: Scheduler name
            width: Image width
            height: Image height

        Returns:
            True if saved successfully
        """
        if not name:
            return False

        self.presets[name] = {
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler": sampler,
            "scheduler": scheduler,
            "width": int(width),
            "height": int(height),
            "created": datetime.now().isoformat(),
        }

        self._save_presets()
        return True

    def delete_preset(self, name: str) -> bool:
        """Delete a preset

        Args:
            name: Preset name to delete

        Returns:
            True if deleted successfully
        """
        # Don't allow deleting default presets
        if name in DEFAULT_PRESETS:
            return False

        if name in self.presets:
            del self.presets[name]
            self._save_presets()
            return True

        return False

    def is_default_preset(self, name: str) -> bool:
        """Check if preset is a default preset

        Args:
            name: Preset name

        Returns:
            True if preset is a default
        """
        return name in DEFAULT_PRESETS

    def export_presets(self, filepath: str) -> bool:
        """Export all presets to a file

        Args:
            filepath: Path to export file

        Returns:
            True if exported successfully
        """
        try:
            with open(filepath, 'w') as f:
                json.dump(self.presets, f, indent=2)
            return True
        except Exception:
            return False

    def import_presets(self, filepath: str) -> int:
        """Import presets from file

        Args:
            filepath: Path to import file

        Returns:
            Number of presets imported
        """
        try:
            with open(filepath, 'r') as f:
                imported = json.load(f)

            count = 0
            for name, preset in imported.items():
                # Don't override default presets
                if name not in DEFAULT_PRESETS:
                    self.presets[name] = preset
                    count += 1

            self._save_presets()
            return count
        except Exception:
            return 0

    def reset_to_defaults(self):
        """Reset all presets to defaults"""
        self.presets = DEFAULT_PRESETS.copy()
        if os.path.exists(PRESETS_FILE):
            os.remove(PRESETS_FILE)


# Singleton
_preset_manager: Optional[PresetManager] = None


def get_preset_manager() -> PresetManager:
    """Get singleton preset manager instance

    Returns:
        PresetManager instance
    """
    global _preset_manager
    if _preset_manager is None:
        _preset_manager = PresetManager()
    return _preset_manager
