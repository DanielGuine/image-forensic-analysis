"""Captura direta: listar webcams, sondar modos e capturar frames em PNG.

Exemplos:
    python -m cli.capture_cli list
    python -m cli.capture_cli probe --index 0
    python -m cli.capture_cli capture --index 0 --count 50 --out capturas/direct_ref
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict

from prnu import capture


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--backend", choices=list(capture.BACKENDS), default=None,
                    help="backend OpenCV (padrão: dshow no Windows, v4l2 no Linux)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list", help="lista webcams")
    p_list.add_argument("--max", type=int, default=10)
    p_probe = sub.add_parser("probe", help="lista modos formato/resolução aceitos")
    p_probe.add_argument("--index", type=int, default=0)
    p_cap = sub.add_parser("capture", help="captura frames em PNG")
    p_cap.add_argument("--index", type=int, default=0)
    p_cap.add_argument("--count", type=int, default=50)
    p_cap.add_argument("--out", required=True)
    p_cap.add_argument("--width", type=int)
    p_cap.add_argument("--height", type=int)
    p_cap.add_argument("--fourcc", help="ex.: YUY2, MJPG (padrão: melhor modo sondado)")
    p_cap.add_argument("--warmup", type=int, default=30)
    p_cap.add_argument("--interval", type=float, default=0.5)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    backend = capture.BACKENDS[args.backend] if args.backend else None

    if args.cmd == "list":
        cams = capture.list_cameras(args.max, backend)
        for c in cams:
            print(f"[{c.index}] backend={c.backend} {c.width}x{c.height} fourcc={c.fourcc or '?'}")
        if not cams:
            print("nenhuma webcam encontrada")
        return 0 if cams else 1

    if args.cmd == "probe":
        modes = capture.probe_modes(args.index, backend)
        for m in modes:
            kind = "sem compressão" if m.uncompressed else "comprimido/outro"
            print(f"{m.fourcc or '?':5} {m.width}x{m.height}  ({kind})")
        best = capture.choose_mode(modes)
        if best:
            print(f"\nmodo sugerido: {best.fourcc} {best.width}x{best.height}")
        return 0 if modes else 1

    width, height, fourcc = args.width, args.height, args.fourcc
    if not (width and height and fourcc):
        best = capture.choose_mode(capture.probe_modes(args.index, backend))
        if best is None:
            print("nenhum modo utilizável encontrado")
            return 1
        width, height, fourcc = width or best.width, height or best.height, fourcc or best.requested_fourcc
        print(f"usando {fourcc} {width}x{height}")
    log = capture.capture_frames(args.index, args.count, args.out, width, height, fourcc,
                                 backend, args.warmup, args.interval)
    print(f"{log['n_images']} imagens em {args.out} (fourcc negociado: {log['negotiated_fourcc'] or '?'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
