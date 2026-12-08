"""Avaliação experimental de um fingerprint: calibração de limiares + métricas.

    python -m cli.evaluate --fingerprints fingerprints_private --kind jpeg \
        --genuine dados/ref_jpg \
        --impostor mesmo_modelo=dados/outra_mesmo_modelo_jpg \
        --impostor outro_modelo=dados/outro_modelo_jpg \
        --cal-fraction 0.5 --write-thresholds --report relatorio_jpeg.json

As imagens genuínas/impostoras NÃO podem ser as usadas no cadastramento. Cada conjunto é
dividido de forma determinística: parte para calibrar limiares e parte para testar. Prefira
sessões/cenas distintas entre as metades (quadros consecutivos da mesma cena inflam o
desempenho). Condições (iluminação, cena, compressão, resolução) podem ser avaliadas
rodando o comando separadamente por pasta; o CSV por imagem permite fatiar a posteriori.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random

from prnu.compare import Comparator, thresholds_filename
from prnu.errors import PrnuError
from prnu.evaluation import calibrate_thresholds, confusion_metrics, evaluate
from prnu.fingerprint import list_images
from prnu.imageio import load_gray
from prnu.compare import classify, score_gray


def _scores(cmp: Comparator, kind: str, paths):
    rows = []
    fp = cmp.fingerprints[kind]
    for p in paths:
        try:
            r = score_gray(load_gray(p), fp)
            rows.append((p, r.pce, r.ncc))
        except PrnuError as exc:
            logging.warning("%s ignorada: %s", os.path.basename(p), exc)
    return rows


def _split(rows, frac, seed):
    rows = sorted(rows)
    random.Random(seed).shuffle(rows)
    n = max(1, int(round(len(rows) * frac)))
    return rows[:n], rows[n:]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--fingerprints", required=True)
    ap.add_argument("--kind", choices=["direct", "jpeg"], required=True)
    ap.add_argument("--genuine", required=True)
    ap.add_argument("--impostor", action="append", required=True, metavar="NOME=DIR")
    ap.add_argument("--cal-fraction", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-thresholds", action="store_true")
    ap.add_argument("--report", default="relatorio.json")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cmp = Comparator.from_directory(args.fingerprints)
    if args.kind not in cmp.fingerprints:
        print(f"fingerprint '{args.kind}' ausente")
        return 1

    gen_cal, gen_test = _split(_scores(cmp, args.kind, list_images(args.genuine)), args.cal_fraction, args.seed)
    imp_cal, imp_test = [], {}
    for spec in args.impostor:
        name, _, d = spec.partition("=")
        c, t = _split(_scores(cmp, args.kind, list_images(d)), args.cal_fraction, args.seed)
        imp_cal += c
        imp_test[name] = t

    th = calibrate_thresholds([(p, n) for _, p, n in gen_cal], [(p, n) for _, p, n in imp_cal])
    print("limiares:", json.dumps({"pce_match": th.pce_match, "pce_nomatch": th.pce_nomatch,
                                   "ncc_match": th.ncc_match}), th.info.get("warnings"))

    test_items = [(True, p, n) for _, p, n in gen_test]
    for rows in imp_test.values():
        test_items += [(False, p, n) for _, p, n in rows]
    report = {"kind": args.kind, "thresholds": th.__dict__, "test_overall": evaluate(test_items, th), "by_impostor_group": {}}
    for name, rows in imp_test.items():
        items = [(True, p, n) for _, p, n in gen_test] + [(False, p, n) for _, p, n in rows]
        report["by_impostor_group"][name] = evaluate(items, th)
    print(json.dumps(report["test_overall"], indent=2))

    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    with open(os.path.splitext(args.report)[0] + ".csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "label", "file", "pce", "ncc", "status"])
        for split, label, rows in ([("cal", "genuine", gen_cal), ("test", "genuine", gen_test)]
                                   + [("cal", "impostor", imp_cal)]
                                   + [("test", f"impostor:{k}", v) for k, v in imp_test.items()]):
            for p, pce, ncc in rows:
                w.writerow([split, label, p, pce, ncc, classify(pce, ncc, th)])
    if args.write_thresholds:
        out = os.path.join(args.fingerprints, thresholds_filename(args.kind))
        th.save(out)
        print("limiares gravados em", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
