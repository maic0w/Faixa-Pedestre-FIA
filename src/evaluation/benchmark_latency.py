"""Benchmark Computacional de Latencia, Memoria e FPS do Pipeline Duplo de Percepcao.

Profiler externo que reutiliza as rotinas existentes em src/perception/ (yolo26n + yolo11n)
sem altera-las, medindo o custo computacional entre resolucoes (640 vs. 960).
Apresenta fallback seguro (SKIPPED_NO_ASSETS) caso frames, pesos .pt ou dependencias
de inferencia nao estejam presentes no ambiente.
"""

import argparse
import csv
import importlib
import importlib.util
from pathlib import Path
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _fmt_num(value: Optional[float], decimals: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


def profile_inference_callables(
    frames: Sequence[Any],
    imgsz_list: Sequence[int],
    ped_fn: Callable[[Any, int], Any],
    veh_fn: Callable[[Any, int], Any],
    warmup: int = 5,
    max_frames: int = 50,
) -> List[Dict[str, Any]]:
    """Executa medicao com warmup, time.perf_counter() e tracemalloc sobre dois callables."""
    if not frames:
        raise ValueError("Lista de frames nao pode ser vazia para perfilamento.")

    results: List[Dict[str, Any]] = []
    total_available = len(frames)

    for imgsz in imgsz_list:
        effective_warmup = min(max(0, warmup), max(0, total_available - 1))
        if max_frames > 0:
            limit = min(total_available, effective_warmup + max_frames)
        else:
            limit = total_available

        subset = frames[:limit]
        warmup_frames = subset[:effective_warmup]
        measured_frames = subset[effective_warmup:]

        for frm in warmup_frames:
            ped_fn(frm, imgsz)
            veh_fn(frm, imgsz)

        ped_times_ms: List[float] = []
        veh_times_ms: List[float] = []
        total_times_ms: List[float] = []

        tracemalloc.start()
        try:
            for frm in measured_frames:
                t0 = time.perf_counter()
                ped_fn(frm, imgsz)
                t1 = time.perf_counter()
                veh_fn(frm, imgsz)
                t2 = time.perf_counter()

                ped_ms = (t1 - t0) * 1000.0
                veh_ms = (t2 - t1) * 1000.0
                ped_times_ms.append(ped_ms)
                veh_times_ms.append(veh_ms)
                total_times_ms.append(ped_ms + veh_ms)

            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        totals_arr = np.asarray(total_times_ms, dtype=float)
        mean_ms = float(np.mean(totals_arr))
        std_ms = float(np.std(totals_arr))
        p95_ms = float(np.percentile(totals_arr, 95))
        fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
        ped_mean_ms = float(np.mean(ped_times_ms))
        veh_mean_ms = float(np.mean(veh_times_ms))
        single_max = max(ped_mean_ms, veh_mean_ms)
        dual_cost_ratio = mean_ms / single_max if single_max > 0 else 1.0
        peak_mem_mb = peak_bytes / (1024.0 * 1024.0)

        results.append({
            "imgsz": int(imgsz),
            "status": "OK",
            "warmup_frames": effective_warmup,
            "measured_frames": len(measured_frames),
            "ped_mean_ms": round(ped_mean_ms, 3),
            "veh_mean_ms": round(veh_mean_ms, 3),
            "mean_ms": round(mean_ms, 3),
            "std_ms": round(std_ms, 3),
            "p95_ms": round(p95_ms, 3),
            "fps": round(fps, 2),
            "dual_cost_ratio": round(dual_cost_ratio, 3),
            "peak_mem_mb": round(peak_mem_mb, 3),
        })

    return results


def _skipped_payload(imgsz_list: Sequence[int], reason: str, frames_dir: Path) -> Dict[str, Any]:
    rows = [
        {
            "imgsz": int(sz),
            "status": "SKIPPED_NO_ASSETS",
            "warmup_frames": 0,
            "measured_frames": 0,
            "ped_mean_ms": None,
            "veh_mean_ms": None,
            "mean_ms": None,
            "std_ms": None,
            "p95_ms": None,
            "fps": None,
            "dual_cost_ratio": None,
            "peak_mem_mb": None,
        }
        for sz in imgsz_list
    ]
    return {
        "status": "SKIPPED_NO_ASSETS",
        "reason": reason,
        "frames_dir": str(frames_dir),
        "results": rows,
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


def run_latency_benchmark(
    frames_dir: Path,
    imgsz_list: Sequence[int],
    warmup: int = 5,
    max_frames: int = 50,
    weights_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Valida ativos e executa o profiler externo sobre src/perception/ com fallback seguro."""
    if not frames_dir.is_dir():
        return _skipped_payload(imgsz_list, f"frames_dir_missing: {frames_dir}", frames_dir)

    image_paths = sorted(
        list(frames_dir.glob("*.png"))
        + list(frames_dir.glob("*.jpg"))
        + list(frames_dir.glob("*.jpeg"))
    )
    if not image_paths:
        return _skipped_payload(imgsz_list, f"frames_dir_empty: {frames_dir}", frames_dir)

    if importlib.util.find_spec("cv2") is None:
        return _skipped_payload(imgsz_list, "missing_dependency: cv2", frames_dir)
    if importlib.util.find_spec("ultralytics") is None:
        return _skipped_payload(imgsz_list, "missing_dependency: ultralytics", frames_dir)

    try:
        find_ped = importlib.import_module("src.perception.findPedestrian")
        find_veh = importlib.import_module("src.perception.findVehicle")
    except Exception as exc:
        return _skipped_payload(imgsz_list, f"perception_import_error: {exc}", frames_dir)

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
        return _skipped_payload(
            imgsz_list,
            f"missing_weights: {', '.join(missing_weights)}",
            frames_dir,
        )

    import cv2

    max_needed = len(image_paths) if max_frames == 0 else min(len(image_paths), max(0, warmup) + max_frames)
    loaded_frames = []
    for img_path in image_paths[:max_needed]:
        frame = cv2.imread(str(img_path))
        if frame is not None:
            loaded_frames.append(frame)

    if not loaded_frames:
        return _skipped_payload(imgsz_list, f"unreadable_frames: {frames_dir}", frames_dir)

    ped_model = find_ped.YOLO(str(ped_weights))
    veh_model = find_veh.YOLO(str(veh_weights))

    rows = profile_inference_callables(
        frames=loaded_frames,
        imgsz_list=imgsz_list,
        ped_fn=lambda frm, sz: find_ped.track_frame(ped_model, frm, imgsz=sz),
        veh_fn=lambda frm, sz: find_veh.track_frame(veh_model, frm, imgsz=sz),
        warmup=warmup,
        max_frames=max_frames,
    )
    return {
        "status": "OK",
        "reason": "completed",
        "frames_dir": str(frames_dir),
        "ped_weights": str(ped_weights),
        "veh_weights": str(veh_weights),
        "results": rows,
    }


def export_latency_reports(payload: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    """Exporta resultados de latencia e FPS em Markdown (.md) e CSV (.csv)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "benchmark_latency.md"
    csv_path = out_dir / "benchmark_latency.csv"

    md_lines = [
        "# Benchmark Computacional: Latência e FPS (Modelo Duplo)",
        "",
        f"- **Status:** `{payload['status']}`",
        f"- **Detalhe:** `{payload['reason']}`",
        f"- **Diretório de Quadros:** `{payload['frames_dir']}`",
        "",
        "| `imgsz` | Status | Warmup | Medidos | Pedestre (ms) | Veículo (ms) | Média Total (ms) | Desvio (ms) | P95 (ms) | FPS | Custo Rel. Duplo | Pico Mem. (MB) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["results"]:
        md_lines.append(
            f"| {r['imgsz']} | `{r['status']}` | {r['warmup_frames']} | {r['measured_frames']} | "
            f"{_fmt_num(r['ped_mean_ms'], 3)} | {_fmt_num(r['veh_mean_ms'], 3)} | "
            f"{_fmt_num(r['mean_ms'], 3)} | {_fmt_num(r['std_ms'], 3)} | {_fmt_num(r['p95_ms'], 3)} | "
            f"{_fmt_num(r['fps'], 2)} | {_fmt_num(r['dual_cost_ratio'], 3)} | {_fmt_num(r['peak_mem_mb'], 3)} |"
        )

    by_sz = {r["imgsz"]: r for r in payload["results"] if r["status"] == "OK"}
    if 640 in by_sz and 960 in by_sz and by_sz[640]["mean_ms"]:
        ratio_960_640 = by_sz[960]["mean_ms"] / by_sz[640]["mean_ms"]
        md_lines.extend([
            "",
            f"- **Razão de latência `960 / 640`:** `{ratio_960_640:.2f}x`",
        ])

    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow([
            "imgsz", "status", "reason", "warmup_frames", "measured_frames",
            "ped_mean_ms", "veh_mean_ms", "mean_ms", "std_ms", "p95_ms",
            "fps", "dual_cost_ratio", "peak_mem_mb",
        ])
        for r in payload["results"]:
            writer.writerow([
                r["imgsz"],
                r["status"],
                payload["reason"],
                r["warmup_frames"],
                r["measured_frames"],
                _fmt_num(r["ped_mean_ms"], 3),
                _fmt_num(r["veh_mean_ms"], 3),
                _fmt_num(r["mean_ms"], 3),
                _fmt_num(r["std_ms"], 3),
                _fmt_num(r["p95_ms"], 3),
                _fmt_num(r["fps"], 2),
                _fmt_num(r["dual_cost_ratio"], 3),
                _fmt_num(r["peak_mem_mb"], 3),
            ])

    return md_path, csv_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ponto de entrada CLI do profiler de latencia e FPS."""
    parser = argparse.ArgumentParser(description="Profiler de latencia e FPS para os detectores em src/perception/.")
    parser.add_argument("--frames-dir", type=Path, default=Path("data/raw/frames"), help="Diretorio com quadros extraidos")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640, 960], help="Resolucoes de inferencia")
    parser.add_argument("--warmup", type=int, default=5, help="Quadros iniciais descartados (warmup)")
    parser.add_argument("--max-frames", type=int, default=50, help="Limite de quadros medidos (0 = todos)")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/evaluation"), help="Diretorio de saida")

    args = parser.parse_args(argv)
    payload = run_latency_benchmark(
        frames_dir=args.frames_dir,
        imgsz_list=args.imgsz,
        warmup=args.warmup,
        max_frames=args.max_frames,
    )
    md_path, csv_path = export_latency_reports(payload, args.out_dir)

    print(f"[LATENCY BENCHMARK] Status: {payload['status']} ({payload['reason']})")
    print(f"Relatorios exportados:\n- Markdown: {md_path}\n- CSV:      {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
