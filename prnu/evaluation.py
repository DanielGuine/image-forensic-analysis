"""Métricas de desempenho e calibração de limiares.

Convenção: positivo = imagem da câmera de referência. Predição positiva = MATCH.
INCONCLUSIVE conta como "não-MATCH" (critério conservador) e sua taxa é reportada à parte.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .compare import INCONCLUSIVE, MATCH, NO_MATCH, Thresholds, classify


def confusion_metrics(y_true: Sequence[bool], statuses: Sequence[str]) -> Dict[str, float]:
    """Accuracy, Precision, Recall, FAR e FRR (``nan`` quando indefinidos)."""
    tp = fp = tn = fn = inc = 0
    for truth, st in zip(y_true, statuses):
        pred = st == MATCH
        inc += st == INCONCLUSIVE
        if truth and pred:
            tp += 1
        elif truth and not pred:
            fn += 1
        elif not truth and pred:
            fp += 1
        else:
            tn += 1
    n = tp + fp + tn + fn

    def div(a: float, b: float) -> float:
        return a / b if b else float("nan")

    return {
        "n": n, "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "accuracy": div(tp + tn, n),
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "FAR": div(fp, fp + tn),
        "FRR": div(fn, fn + tp),
        "inconclusive_rate": div(inc, n),
    }


def calibrate_thresholds(
    genuine: Sequence[Tuple[float, float]],
    impostor: Sequence[Tuple[float, float]],
    nomatch_percentile: float = 95.0,
) -> Thresholds:
    """Calibra limiares a partir de pares ``(pce, ncc)`` de imagens genuínas e impostoras.

    * ``pce_match`` / ``ncc_match``: máximo observado entre impostores (FAR empírico = 0 na
      calibração). Com poucos impostores esse máximo é instável; veja ``info.warnings``.
    * ``pce_nomatch``: percentil dos PCE de impostores (por padrão 95); abaixo dele a imagem
      comporta-se como a maioria dos impostores => NO MATCH. Entre ``pce_nomatch`` e
      ``pce_match`` => INCONCLUSIVE.
    """
    if not len(genuine) or not len(impostor):
        raise ValueError("calibração exige imagens genuínas e impostoras")
    imp_pce = np.array([p for p, _ in impostor])
    imp_ncc = np.array([n for _, n in impostor])
    gen_pce = np.array([p for p, _ in genuine])
    pce_match = float(imp_pce.max())
    pce_nomatch = min(float(np.percentile(imp_pce, nomatch_percentile)), pce_match)
    warnings: List[str] = []
    if len(impostor) < 30:
        warnings.append("menos de 30 imagens impostoras: limiar pouco confiável")
    if len(genuine) < 30:
        warnings.append("menos de 30 imagens genuínas: estimativa de FRR pouco confiável")
    if gen_pce.min() <= pce_match:
        warnings.append("genuínas e impostoras se sobrepõem: espere FRR > 0 ou INCONCLUSIVE")
    return Thresholds(
        pce_match=pce_match,
        pce_nomatch=pce_nomatch,
        ncc_match=float(imp_ncc.max()),
        info={
            "n_genuine": len(genuine),
            "n_impostor": len(impostor),
            "genuine_pce_min": float(gen_pce.min()),
            "genuine_pce_median": float(np.median(gen_pce)),
            "impostor_pce_max": pce_match,
            "nomatch_percentile": nomatch_percentile,
            "warnings": warnings,
        },
    )


def evaluate(
    items: Sequence[Tuple[bool, float, float]], th: Thresholds
) -> Dict[str, float]:
    """Métricas para itens ``(is_genuine, pce, ncc)`` com os limiares dados."""
    truth = [t for t, _, _ in items]
    statuses = [classify(p, n, th) for _, p, n in items]
    return confusion_metrics(truth, statuses)


__all__ = ["confusion_metrics", "calibrate_thresholds", "evaluate", "MATCH", "NO_MATCH", "INCONCLUSIVE"]
