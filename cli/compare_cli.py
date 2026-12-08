"""Compara uma imagem com os fingerprints de um diretório.

    python -m cli.compare_cli --fingerprints fingerprints_private foto.jpg [--pipeline direct|jpeg]
"""

from __future__ import annotations

import argparse
import json
import logging

from prnu.compare import Comparator
from prnu.errors import PrnuError


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--fingerprints", required=True)
    ap.add_argument("--pipeline", choices=["direct", "jpeg"], default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        res = Comparator.from_directory(args.fingerprints).compare(args.image, args.pipeline)
    except PrnuError as exc:
        print(f"erro: {exc}")
        return 1
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
