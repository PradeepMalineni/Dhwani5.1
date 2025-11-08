"""Service wrapper around the sign recognition model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch

from .transformer_model import SignTransformer


class SignRecognitionService:
    def __init__(
        self,
        checkpoint: Path,
        label_map_path: Optional[Path] = None,
        device: str = "auto",
        batch_size: int = 32,
        top_k: int = 5,
    ) -> None:
        self.device = self._resolve_device(device)
        self.batch_size = batch_size
        self.top_k = top_k

        self.label_map = self._load_label_map(label_map_path) if label_map_path else None
        vocab_size = len(self.label_map) if self.label_map else 1000
        
        # Create inverse label map (index -> label_name) - same as label_map since it's already inverted
        self.inv_label_map = self.label_map if self.label_map else {}

        self.model = SignTransformer(
            vocab_size=vocab_size,
            max_seq_len=60  # Match training configuration
        )
        state = torch.load(checkpoint, map_location=self.device)
        model_state = state["model_state_dict"] if "model_state_dict" in state else state
        self.model.load_state_dict(model_state)
        self.model.to(self.device)
        self.model.eval()

    def _resolve_device(self, device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _load_label_map(self, label_map_path: Path) -> Dict[int, str]:
        """Load label map and return as {index: label_name} mapping."""
        mapping = json.loads(Path(label_map_path).read_text())
        # Convert from {label_name: index} to {index: label_name}
        return {int(v): k for k, v in mapping.items()}

    def predict(self, batches: Iterable[torch.Tensor]) -> List[dict]:
        results: List[dict] = []
        with torch.no_grad():
            for batch in batches:
                batch = batch.to(self.device)
                outputs = self.model(batch)
                probs = torch.softmax(outputs["word_prediction"], dim=-1)
                confidence = outputs["confidence"].squeeze(-1)

                topk = torch.topk(probs, k=self.top_k, dim=-1)
                for i in range(batch.size(0)):
                    entries = []
                    for score, index in zip(topk.values[i], topk.indices[i]):
                        label = (
                            self.label_map.get(index.item(), f"SIGN_{index.item()}")
                            if self.label_map
                            else f"SIGN_{index.item()}"
                        )
                        entries.append({
                            "label": label,
                            "index": int(index.item()),
                            "score": float(score.item()),
                        })

                    results.append(
                        {
                            "topk": entries,
                            "best_label": entries[0]["label"],
                            "best_index": entries[0]["index"],
                            "confidence": float(confidence[i].item()),
                        }
                    )

        return results

