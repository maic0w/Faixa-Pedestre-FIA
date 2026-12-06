"""Renderizador CLI de Video Demo com Bounding Boxes, Tracking, Ancoragem e HUD.

Le os quadros extraidos, executa o modelo duplo existente (yolo26n.pt para pedestres
e yolo11n.pt para veiculos) com ByteTrack e renderiza um video .mp4 anotado.
Opcionalmente exporta predições normalizadas no formato YOLO (.txt, 6 colunas)
e exibe no HUD o escore do Indice de Conflito Observacional (ICO) do Contrato C.
"""

import argparse
from dataclasses import dataclass
import importlib
import importlib.util
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import unicodedata

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PEDESTRIAN_CLASSES: List[int] = [0]
VEHICLE_CLASSES: List[int] = [1, 2, 3, 5, 7]

COCO_CLASS_NAMES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Cores BGR de alto contraste por categoria
CATEGORY_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    0: (0, 220, 100),   # Pedestre: verde/ciano
    1: (0, 225, 255),   # Bicicleta: amarelo
    3: (0, 225, 255),   # Motocicleta: amarelo
    2: (30, 100, 255),  # Carro: laranja/vermelho
    5: (30, 100, 255),  # Onibus: laranja/vermelho
    7: (30, 100, 255),  # Caminhao: laranja/vermelho
}
DEFAULT_COLOR_BGR: Tuple[int, int, int] = (200, 200, 200)
GROUND_ANCHOR_BGR: Tuple[int, int, int] = (255, 0, 255)


@dataclass
class DetectedAgent:
    """Agente detectado/rastreado em coordenadas absolutas de pixel [x1, y1, x2, y2]."""
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: str
    confidence: float
    track_id: Optional[int] = None

    @property
    def ground_point(self) -> Tuple[int, int]:
        """Ponto de ancoragem no solo: centro da base inferior (u, v) = ((x1+x2)/2, y2)."""
        u = int(round((self.x1 + self.x2) / 2.0))
        v = int(round(self.y2))
        return (u, v)


def _natural_sort_key(path: Path) -> List[Any]:
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _ascii_hud(text: str) -> str:
    """Remove acentos para renderizacao limpa em cv2.putText (Hershey fonts)."""
    normalized = unicodedata.normalize("NFKD", text)
    return normalized.encode("ascii", "ignore").decode("ascii")


def load_ico_hud_summary(contract_c_path: Optional[Path]) -> Optional[str]:
    """Le um JSON do Contrato C via src/decision/ico.py e formata texto observacional do HUD."""
    if contract_c_path is None:
        return None
    if not contract_c_path.is_file():
        raise FileNotFoundError(f"Arquivo do Contrato C nao encontrado: {contract_c_path}")

    from src.decision.ico import ICOCalculator

    summaries = ICOCalculator().evaluate_contract_c(contract_c_path)
    if not summaries:
        return "ICO: N/A (Indefinido) - Indicador Observacional"

    valid = [s for s in summaries if s.get("ico_score") is not None]
    if valid:
        chosen = max(valid, key=lambda s: float(s["ico_score"]))
        ico_val = float(chosen["ico_score"])
        faixa = _ascii_hud(str(chosen.get("risk_level", "N/A")))
        return f"ICO: {ico_val:.1f} ({faixa}) - Indicador Observacional"

    return "ICO: N/A (Indefinido) - Indicador Observacional"


def export_yolo_predictions(
    agents: Sequence[DetectedAgent],
    img_width: int,
    img_height: int,
    out_txt_path: Path,
) -> Path:
    """Exporta predições no formato YOLO normalizado com 6 colunas."""
    out_txt_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []

    if img_width > 0 and img_height > 0:
        for ag in agents:
            x1 = max(0.0, min(float(img_width), ag.x1))
            y1 = max(0.0, min(float(img_height), ag.y1))
            x2 = max(0.0, min(float(img_width), ag.x2))
            y2 = max(0.0, min(float(img_height), ag.y2))

            xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / img_width))
            yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / img_height))
            bw = max(0.0, min(1.0, (x2 - x1) / img_width))
            bh = max(0.0, min(1.0, (y2 - y1) / img_height))
            lines.append(f"{ag.class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {ag.confidence:.4f}")

    content = ("\n".join(lines) + "\n") if lines else ""
    out_txt_path.write_text(content, encoding="utf-8")
    return out_txt_path


def draw_frame_annotations(
    frame: Any,
    agents: Sequence[DetectedAgent],
    frame_idx: int,
    total_frames: int,
    ico_hud_text: Optional[str] = None,
) -> Any:
    """Desenha bounding boxes, rotulos com fundo solido, ancoragem no solo e HUD superior."""
    import cv2

    canvas = frame.copy()
    h, w = canvas.shape[:2]

    qtd_ped = 0
    qtd_veic = 0

    for ag in agents:
        if ag.class_id in PEDESTRIAN_CLASSES:
            qtd_ped += 1
        elif ag.class_id in VEHICLE_CLASSES:
            qtd_veic += 1

        color = CATEGORY_COLORS_BGR.get(ag.class_id, DEFAULT_COLOR_BGR)
        x1 = int(round(max(0.0, min(float(w - 1), ag.x1))))
        y1 = int(round(max(0.0, min(float(h - 1), ag.y1))))
        x2 = int(round(max(0.0, min(float(w - 1), ag.x2))))
        y2 = int(round(max(0.0, min(float(h - 1), ag.y2))))

        # 1. Bounding box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        # 2. Rotulo com fundo solido legivel
        if ag.track_id is not None:
            label = f"ID #{ag.track_id} | {ag.class_name} {ag.confidence:.2f}"
        else:
            label = f"{ag.class_name} {ag.confidence:.2f}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.48
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        pad_x, pad_y = 4, 4

        lbl_top = max(0, y1 - th - 2 * pad_y)
        lbl_bottom = lbl_top + th + 2 * pad_y
        lbl_left = max(0, min(w - tw - 2 * pad_x, x1))
        lbl_right = min(w - 1, lbl_left + tw + 2 * pad_x)

        cv2.rectangle(canvas, (lbl_left, lbl_top), (lbl_right, lbl_bottom), color, -1)
        cv2.putText(
            canvas,
            label,
            (lbl_left + pad_x, lbl_bottom - pad_y - baseline // 2),
            font,
            font_scale,
            (15, 15, 15),
            thickness,
            cv2.LINE_AA,
        )

        # 3. Marcador circular destacado na base inferior central (contato com o solo)
        u, v = ag.ground_point
        u = max(0, min(w - 1, u))
        v = max(0, min(h - 1, v))
        cv2.circle(canvas, (u, v), 6, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(canvas, (u, v), 4, GROUND_ANCHOR_BGR, -1, cv2.LINE_AA)

    # 4. Barra HUD superior semitransparente
    hud_lines = [
        f"PedestrianConflict-SE | Quadro {frame_idx:03d}/{total_frames:03d}",
        f"Pedestres: {qtd_ped} | Veiculos: {qtd_veic}",
    ]
    if ico_hud_text:
        hud_lines.append(_ascii_hud(ico_hud_text))

    line_height = 22
    hud_height = min(h, 14 + len(hud_lines) * line_height)
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_height), (20, 24, 32), -1)
    cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0.0, canvas)

    for idx_line, text in enumerate(hud_lines):
        y_text = 20 + idx_line * line_height
        cv2.putText(
            canvas,
            text,
            (12, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )

    return canvas


def render_annotated_video(
    frame_paths: Sequence[Path],
    output_path: Path,
    detect_fn: Callable[[Any], Sequence[DetectedAgent]],
    fps: float = 6.0,
    ico_hud_text: Optional[str] = None,
    export_preds_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Lê quadros ordenados, anota via detect_fn e grava arquivo .mp4."""
    import cv2

    if not frame_paths:
        raise ValueError("Lista de quadros para renderizacao nao pode ser vazia.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if export_preds_dir is not None:
        export_preds_dir.mkdir(parents=True, exist_ok=True)

    total_frames = len(frame_paths)
    writer = None
    target_size: Optional[Tuple[int, int]] = None
    rendered_frames = 0
    exported_files = 0
    total_detections = 0

    try:
        for idx, frame_path in enumerate(frame_paths, start=1):
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue

            if target_size is None:
                h, w = frame.shape[:2]
                target_size = (w, h)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), target_size)
                if not writer.isOpened():
                    raise RuntimeError(f"Nao foi possivel inicializar VideoWriter para: {output_path}")
            elif (frame.shape[1], frame.shape[0]) != target_size:
                frame = cv2.resize(frame, target_size)

            h, w = frame.shape[:2]
            agents = list(detect_fn(frame))
            total_detections += len(agents)

            if export_preds_dir is not None:
                export_yolo_predictions(
                    agents=agents,
                    img_width=w,
                    img_height=h,
                    out_txt_path=export_preds_dir / f"{frame_path.stem}.txt",
                )
                exported_files += 1

            annotated = draw_frame_annotations(
                frame=frame,
                agents=agents,
                frame_idx=idx,
                total_frames=total_frames,
                ico_hud_text=ico_hud_text,
            )
            writer.write(annotated)
            rendered_frames += 1
    finally:
        if writer is not None:
            writer.release()

    if rendered_frames == 0:
        raise RuntimeError("Nenhum quadro valido pode ser lido para renderizar o video.")

    return {
        "status": "OK",
        "reason": "completed",
        "output_path": str(output_path),
        "frames_rendered": rendered_frames,
        "fps": float(fps),
        "resolution": f"{target_size[0]}x{target_size[1]}" if target_size else "N/A",
        "total_detections": total_detections,
        "exported_preds_count": exported_files,
        "export_preds_dir": str(export_preds_dir) if export_preds_dir else None,
    }


def _resolve_weights(weights_name: str, search_dirs: Sequence[Path]) -> Optional[Path]:
    candidate = Path(weights_name)
    if candidate.is_file():
        return candidate
    for folder in search_dirs:
        joined = folder / weights_name
        if joined.is_file():
            return joined
    return None


def _extract_agents_from_result(result: Any) -> List[DetectedAgent]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxy_list = boxes.xyxy.cpu().tolist()
    conf_list = boxes.conf.cpu().tolist()
    cls_list = boxes.cls.int().cpu().tolist()
    id_list = boxes.id.int().cpu().tolist() if getattr(boxes, "id", None) is not None else [None] * len(xyxy_list)

    agents: List[DetectedAgent] = []
    for box, conf, cid, tid in zip(xyxy_list, conf_list, cls_list, id_list):
        x1, y1, x2, y2 = box
        agents.append(
            DetectedAgent(
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
                class_id=int(cid),
                class_name=COCO_CLASS_NAMES.get(int(cid), f"class_{cid}"),
                confidence=float(conf),
                track_id=int(tid) if tid is not None else None,
            )
        )
    return agents


def _skipped_result(output_path: Path, reason: str) -> Dict[str, Any]:
    return {
        "status": "SKIPPED_NO_ASSETS",
        "reason": reason,
        "output_path": str(output_path),
        "frames_rendered": 0,
        "total_detections": 0,
        "exported_preds_count": 0,
    }


def run_render_pipeline(
    frames_dir: Path,
    output_path: Path,
    fps: float = 6.0,
    imgsz: int = 640,
    conf: float = 0.25,
    contract_c_path: Optional[Path] = None,
    export_preds_dir: Optional[Path] = None,
    weights_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Valida ativos, executa modelo duplo (yolo26n + yolo11n) com ByteTrack e renderiza o demo."""
    if not frames_dir.is_dir():
        return _skipped_result(output_path, f"frames_dir_missing: {frames_dir}")

    frame_paths = sorted(
        list(frames_dir.glob("*.png"))
        + list(frames_dir.glob("*.jpg"))
        + list(frames_dir.glob("*.jpeg")),
        key=_natural_sort_key,
    )
    if not frame_paths:
        return _skipped_result(output_path, f"frames_dir_empty: {frames_dir}")

    if importlib.util.find_spec("cv2") is None:
        return _skipped_result(output_path, "missing_dependency: cv2")
    if importlib.util.find_spec("ultralytics") is None:
        return _skipped_result(output_path, "missing_dependency: ultralytics")

    try:
        find_ped = importlib.import_module("src.perception.findPedestrian")
        find_veh = importlib.import_module("src.perception.findVehicle")
    except Exception as exc:
        return _skipped_result(output_path, f"perception_import_error: {exc}")

    search_dirs = [Path.cwd(), PROJECT_ROOT]
    if weights_dir is not None:
        search_dirs.insert(0, weights_dir)

    ped_weights = _resolve_weights(find_ped.MODEL_WEIGHTS, search_dirs)
    veh_weights = _resolve_weights(find_veh.MODEL_WEIGHTS, search_dirs)
    missing_weights = []
    if ped_weights is None:
        missing_weights.append(find_ped.MODEL_WEIGHTS)
    if veh_weights is None:
        missing_weights.append(find_veh.MODEL_WEIGHTS)
    if missing_weights:
        return _skipped_result(output_path, f"missing_weights: {', '.join(missing_weights)}")

    ico_hud_text = load_ico_hud_summary(contract_c_path) if contract_c_path else None

    ped_model = find_ped.YOLO(str(ped_weights))
    veh_model = find_veh.YOLO(str(veh_weights))

    def _detect_and_track(frame: Any) -> List[DetectedAgent]:
        ped_res = ped_model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=PEDESTRIAN_CLASSES,
            conf=conf,
            imgsz=imgsz,
            verbose=False,
        )
        veh_res = veh_model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=VEHICLE_CLASSES,
            conf=conf,
            imgsz=imgsz,
            verbose=False,
        )
        agents: List[DetectedAgent] = []
        if ped_res:
            agents.extend(_extract_agents_from_result(ped_res[0]))
        if veh_res:
            agents.extend(_extract_agents_from_result(veh_res[0]))
        return agents

    return render_annotated_video(
        frame_paths=frame_paths,
        output_path=output_path,
        detect_fn=_detect_and_track,
        fps=fps,
        ico_hud_text=ico_hud_text,
        export_preds_dir=export_preds_dir,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ponto de entrada CLI do renderizador de video demo."""
    parser = argparse.ArgumentParser(
        description="Renderiza video .mp4 anotado com bounding boxes, tracking ByteTrack, ancoragem no solo e HUD."
    )
    parser.add_argument("--frames-dir", type=Path, default=Path("data/raw/frames"), help="Diretorio de frames")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/demo/pedestrian_conflict_demo.mp4"),
        help="Caminho do video .mp4 de saida",
    )
    parser.add_argument("--fps", type=float, default=6.0, help="FPS do video gerado (padrao: 6.0)")
    parser.add_argument("--imgsz", type=int, default=640, help="Resolucao de inferencia YOLO (padrao: 640)")
    parser.add_argument("--conf", type=float, default=0.25, help="Limiar de confianca (padrao: 0.25)")
    parser.add_argument(
        "--contract-c",
        type=Path,
        default=None,
        help="JSON opcional do Contrato C para exibir escore e faixa do ICO no HUD",
    )
    parser.add_argument(
        "--export-preds-dir",
        type=Path,
        default=None,
        help="Diretorio opcional para exportar .txt YOLO normalizado (6 colunas)",
    )

    args = parser.parse_args(argv)
    summary = run_render_pipeline(
        frames_dir=args.frames_dir,
        output_path=args.output,
        fps=args.fps,
        imgsz=args.imgsz,
        conf=args.conf,
        contract_c_path=args.contract_c,
        export_preds_dir=args.export_preds_dir,
    )

    if summary["status"] != "OK":
        print(f"[RENDER DEMO] Status: {summary['status']} ({summary['reason']})")
        return 0

    print(
        f"[RENDER DEMO] Status: OK | {summary['frames_rendered']} quadros | "
        f"{summary['resolution']} @ {summary['fps']:.1f} FPS | "
        f"Deteccoes totais: {summary['total_detections']}"
    )
    print(f"Video salvo em: {summary['output_path']}")
    if summary.get("export_preds_dir"):
        print(f"Predicoes YOLO ({summary['exported_preds_count']} arquivos) salvas em: {summary['export_preds_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
