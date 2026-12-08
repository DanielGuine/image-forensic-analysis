"""Cadastramento dos fingerprints (independente da verificação).

    python -m cli.enroll_cli direct --input capturas/direct_ref --output fingerprints_private/fingerprint_direct.npz
    python -m cli.enroll_cli jpeg   --input capturas/camera_app --output fingerprints_private/fingerprint_jpeg.npz

O diretório JPEG deve conter os JPGs originais do app Câmera do Windows, sem edição ou
reexportação. Os arquivos de entrada nunca são modificados.
"""

from __future__ import annotations

import argparse
import json
import logging
import os

from prnu.errors import PrnuError
from prnu.fingerprint import build_fingerprint, list_images


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("kind", choices=["direct", "jpeg"])
    ap.add_argument("--input", required=True, help="diretório com as imagens de cadastramento")
    ap.add_argument("--output", required=True, help="arquivo .npz de saída")
    ap.add_argument("--label", default="", help="identificação livre da câmera (metadado)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    extra = {"camera_label": args.label}
    log_path = os.path.join(args.input, "capture_log.json")
    if args.kind == "direct" and os.path.isfile(log_path):
        with open(log_path, encoding="utf-8") as fh:
            cl = json.load(fh)
        extra["capture"] = {k: cl.get(k) for k in
                            ("backend", "negotiated_fourcc", "frame_width", "frame_height", "camera_properties")}
    elif args.kind == "jpeg":
        extra["capture"] = {"source": "Câmera do Windows (JPG originais)"}

    try:
        files = list_images(args.input)
        fp = build_fingerprint(files, args.kind, extra_metadata=extra)
    except PrnuError as exc:
        print(f"erro: {exc}")
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fp.save(args.output)
    m = fp.metadata
    print(f"fingerprint {args.kind}: {m['width']}x{m['height']}, {m['n_images']} imagens, "
          f"split-half PCE = {m['split_half_pce']}")
    print("(split-half PCE baixo indica cadastramento fraco: poucas imagens, cenas inadequadas ou muita compressão)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
