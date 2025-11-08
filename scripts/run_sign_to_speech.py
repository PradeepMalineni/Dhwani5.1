#!/usr/bin/env python3
"""CLI entry point for the Dhwani 5.1 sign-to-speech pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import click

from src.pipeline.sign_to_speech import SignToSpeechPipeline


def _progress(stage: str, progress: float, payload: dict) -> None:
    click.echo(f"[{progress:.0%}] {stage}: {json.dumps(payload)}")


@click.command()
@click.option("--config", type=click.Path(path_type=Path), default=Path("configs/sign_to_speech.yaml"))
@click.option("--video", "video_path", type=click.Path(path_type=Path), required=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("outputs"))
@click.option("--force-reextract", is_flag=True, help="Force re-extraction of landmarks")
def main(config: Path, video_path: Path, output_dir: Path, force_reextract: bool) -> None:
    pipeline = SignToSpeechPipeline.from_yaml(config)
    result = pipeline.run(
        video_path=video_path,
        output_dir=output_dir,
        progress_callback=_progress,
        force_reextract=force_reextract,
    )
    click.echo("Pipeline completed.")
    click.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

