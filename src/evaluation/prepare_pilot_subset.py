"""Utilitario de amostragem estratificada para contingencia de Ground Truth.

Seleciona 1 a cada `step` quadros (padrao: step=5, ~31 quadros a partir dos 153
extraidos), copia as imagens para --out-dir e cria a pasta irmã `labels/` vazia
pronta para receber as anotacoes exportadas do CVAT/Label Studio no padrao YOLO.
"""

import argparse
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List, Optional, Sequence


def _natural_sort_key(path: Path) -> List[Any]:
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def prepare_pilot_subset(
    frames_dir: Path = Path("data/raw/frames"),
    step: int = 5,
    out_dir: Path = Path("data/annotations/piloto_30/images"),
) -> Dict[str, Any]:
    """Seleciona subconjunto estratificado (1 a cada `step` quadros) e prepara pastas de anotacao."""
    if step < 1:
        raise ValueError("Parametro --step deve ser inteiro >= 1.")
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Diretorio de quadros nao encontrado: {frames_dir}")

    frame_paths = sorted(
        list(frames_dir.glob("*.png"))
        + list(frames_dir.glob("*.jpg"))
        + list(frames_dir.glob("*.jpeg")),
        key=_natural_sort_key,
    )
    if not frame_paths:
        raise FileNotFoundError(f"Nenhuma imagem encontrada em: {frames_dir}")

    selected_paths = frame_paths[::step]

    out_dir.mkdir(parents=True, exist_ok=True)
    labels_dir = out_dir.parent / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    copied_files: List[str] = []
    for src_file in selected_paths:
        dst_file = out_dir / src_file.name
        shutil.copy2(src_file, dst_file)
        copied_files.append(dst_file.name)

    return {
        "frames_dir": str(frames_dir),
        "total_source_frames": len(frame_paths),
        "step": step,
        "selected_count": len(copied_files),
        "images_dir": str(out_dir),
        "labels_dir": str(labels_dir),
        "copied_files": copied_files,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ponto de entrada CLI do extrator de subconjunto piloto estratificado."""
    parser = argparse.ArgumentParser(
        description="Seleciona subconjunto estratificado de quadros para rotulagem piloto no CVAT."
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=Path("data/raw/frames"),
        help="Diretorio de entrada com os quadros extraidos (padrao: data/raw/frames)",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=5,
        help="Passo de amostragem estratificada (padrao: 5 -> ~31 quadros de 153)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/annotations/piloto_30/images"),
        help="Diretorio de destino das imagens selecionadas",
    )

    args = parser.parse_args(argv)
    summary = prepare_pilot_subset(frames_dir=args.frames_dir, step=args.step, out_dir=args.out_dir)

    print(
        f"[PILOT SUBSET] {summary['selected_count']}/{summary['total_source_frames']} quadros "
        f"copiados (step={summary['step']}) para '{summary['images_dir']}'."
    )
    print(f"Pasta de rotulos preparada em: '{summary['labels_dir']}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
