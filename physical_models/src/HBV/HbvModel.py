"""HBV (Hydrologiska byrans vattenavdelning) hydrologic simulation model.

This module provides a Python translation of the original HBV routine.
The implementation keeps the same input/output meaning as the source code.
https://github.com/VT-Hydroinformatics/16-Intro-Modeling-HBV/tree/master/HBV
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

CFR = 0.05 # Usually FIXED  Refreezing coefficient (use default value of 0.05)
CWH = 0.1 # Usually FIXED  Water holding capacity (use default value of 0.1)

def SnowRoutine(Precip, Temp, SFCF, TT, CFMAX) -> pd.DataFrame:
    """Calculate snow accumulation and melt.

    Parameters
    ----------
    P : Sequence[float]
        Daily precipitation time series (mm/d).
    Temp : Sequence[float]
        Daily mean temperature time series (deg C).
    pars : Sequence[float]
        Model parameters in this order:
        [FC, beta, LP, SFCF, TT, CFMAX, k0, k1, k2, UZL, PERC, MAXBAS]

    Returns
    -------
    pandas.DataFrame
        Columns: SWE, SF.
    """
    Precip = np.asarray(Precip, dtype=float).flatten()
    Temp = np.asarray(Temp, dtype=float).flatten()

    n= min(len(Precip), len(Temp))
    if n == 0:
        return pd.DataFrame(columns=["SWE", "SF", "INC", "SP", "WC"])

    SF = np.zeros(n, dtype=float)
    SWE = np.zeros(n, dtype=float)
    INC = np.zeros(n, dtype=float)
    SPn = np.zeros(n, dtype=float)
    WCn = np.zeros(n, dtype=float)
    SWE[0] = 0.0
    SP = 0.0 # Total simulated snow
    WC = 0.0 # Total water amount

    for t in range(1, n):
        inc = 0.0

        if SP > 0:
            # 计算降雪量
            if Precip[t] > 0:
                if Temp[t] > TT:
                    WC = WC + Precip[t]
                else:
                    SP = SP + Precip[t] * SFCF
                    SF[t] = Precip[t] * SFCF
            # 计算融雪量和冻结量
            if Temp[t] > TT:
                melt = CFMAX * (Temp[t] - TT)
                if melt > SP:
                    inc = SP + WC
                    WC = 0.0
                    SP = 0.0
                else:
                    SP = SP - melt
                    WC = WC + melt
                    # 积雪层中留存一部分水
                    if WC >= CWH * SP:
                        inc = WC - CWH * SP
                        WC = CWH * SP
            else:
                refreeze = CFR * CFMAX * (TT - Temp[t])
                if refreeze > WC:
                    refreeze = WC
                SP = SP + refreeze
                WC = WC - refreeze
                SF[t] = Precip[t] * SFCF
        else:
            if Temp[t] > TT:
                inc = Precip[t]
            else:
                SP = Precip[t] * SFCF
                SF[t] = Precip[t] * SFCF

        SWE[t] = SP + WC
        INC[t] = inc
        SPn[t] = SP
        WCn[t] = WC        
    return pd.DataFrame({"SWE": SWE, "SF": SF, "INC": INC, "SP": SPn, "WC": WCn})

def SoilMoistureRoutine(PET, INC, SPn, WCn, FC, beta, LP) -> pd.DataFrame:
    """Calculate soil moisture."""
    PET = np.asarray(PET, dtype=float).flatten()

    n = len(PET)
    if n == 0:
        return pd.DataFrame(columns=["R", "soil"])
    SM = FC
    AET = np.zeros(n, dtype=float)
    R = np.zeros(n, dtype=float)
    soil = np.zeros(n, dtype=float)
    w = np.zeros(n, dtype=float)

    for t in range(1, n):
    # 入渗量，SM和rQ共同构成inc
        rQ = 0.0
        old_SM = SM
        inc = INC[t]
        SP = SPn[t]
        WC = WCn[t]
        if inc > 0:
            if inc < 1:
                y = inc
            else:
                m = int(np.floor(inc))
                y = inc - m
                for _ in range(m):
                    dQdP = (SM / FC) ** beta if FC != 0 else 1.0
                    if dQdP > 1:
                        dQdP = 1.0
                    SM = SM + 1.0 - dQdP
                    rQ = rQ + dQdP

            dQdP = (SM / FC) ** beta if FC != 0 else 1.0
            if dQdP > 1:
                dQdP = 1.0
            SM = SM + (1.0 - dQdP) * y
            rQ = rQ + dQdP * y

        mean_SM = (SM + old_SM) / 2.0
        #饱和土壤含水量
        lpfc = LP * FC
        # 实际蒸散量
        if mean_SM < lpfc and lpfc != 0:
            AET[t] = PET[t] * mean_SM / lpfc
        else:
            AET[t] = PET[t]

        if (SP + WC) > 0:
            AET[t] = 0.0
        SM = SM - AET[t]

        if SM < 0:
            soil[t] = 0.0
            SM = 0.0
        soil[t] = SM
        R[t] = rQ
        w[t] = inc

    return pd.DataFrame({"R": R, "soil": soil})

def ResponseRoutine(R, soil, routing, k0, k1, k2, UZL, PERC, MAXBAS) -> pd.DataFrame:
    """Calculate runoff response."""
    n = min(len(R), len(soil))
    if n == 0:
        return pd.DataFrame(columns=["q", "qs", "qi", "qb"])

    SUZ = 0.0
    SLZ = 0.0
    Storage = np.zeros(n, dtype=float)
    S1 = np.zeros(n, dtype=float)
    S2 = np.zeros(n, dtype=float)
    Q_STZ = np.zeros(n, dtype=float)
    Q_SUZ = np.zeros(n, dtype=float)
    Q_SLZ = np.zeros(n, dtype=float)
    Qgen = np.zeros(n, dtype=float)

    for t in range(1, n):
        rQ = R[t]
        SUZ = SUZ + rQ
        # 实际渗漏不超过上层库容。
        perc_eff = min(PERC, max(SUZ, 0.0))
        SLZ = SLZ + perc_eff
        SUZ = max(SUZ - perc_eff, 0.0)

        if SUZ < UZL:
            Q_STZ[t] = 0.0
        else:
            Q_STZ[t] = (SUZ - UZL) * k0

        # 出流不能为负，且不应超过可用库容，避免状态被过量抽空为负。
        Q_STZ[t] = min(max(Q_STZ[t], 0.0), max(SUZ, 0.0))
        Q_SUZ[t] = min(max(SUZ * k1, 0.0), max(SUZ - Q_STZ[t], 0.0))
        Q_SLZ[t] = min(max(SLZ * k2, 0.0), max(SLZ, 0.0))

        SUZ = max(SUZ - Q_SUZ[t] - Q_STZ[t], 0.0)
        SLZ = max(SLZ - Q_SLZ[t], 0.0)

        S1[t] = SUZ
        S2[t] = SLZ

        Qgen[t] = Q_STZ[t] + Q_SUZ[t] + Q_SLZ[t]
        Storage[t] = S1[t] + S2[t] + soil[t]

    if routing == 1:
        weights = _triangular_routing_weights(MAXBAS)
        qs = np.convolve(Q_STZ, weights, mode="full")[:n]
        qi = np.convolve(Q_SUZ, weights, mode="full")[:n]
        qb = np.convolve(Q_SLZ, weights, mode="full")[:n]
        q = np.convolve(Qgen, weights, mode="full")[:n]
    else:
        qs = Q_STZ
        qi = Q_SUZ
        qb = Q_SLZ
        q = Qgen
    return pd.DataFrame({"q": q, "qs": qs, "qi": qi, "qb": qb})


def _triangular_routing_weights(maxbas: float, step: float = 0.005) -> np.ndarray:
    """Build triangular routing weights equivalent to the original routine."""
    if maxbas <= 0:
        return np.array([1.0], dtype=float)

    i = np.arange(0.0, maxbas + step, step, dtype=float)
    h = np.zeros_like(i)

    left = i < (maxbas / 2.0)
    right = ~left

    h[left] = step * (i[left] * 4.0 / (maxbas ** 2))
    h[right] = step * (4.0 / maxbas - i[right] * 4.0 / (maxbas ** 2))
    h = np.clip(h, 0.0, None)

    stride = (len(i) - 1) / maxbas
    if maxbas % 1 > 0:
        edges = np.arange(1.0, len(i) + 1.0, stride)
        edges = np.append(edges, len(i))
    else:
        edges = np.arange(1.0, len(i) + 1.0, stride)

    weights = np.zeros(len(edges), dtype=float)
    for k in range(1, len(edges)):
        # R uses 1-based inclusive slices; convert to 0-based inclusive slices.
        start = max(int(np.floor(edges[k - 1])) - 1, 0)
        end = max(int(np.floor(edges[k])) - 1, 0)
        weights[k] = np.sum(h[start : end + 1])

    weights = weights[1:]
    denom = np.nansum(weights)
    if denom > 0:
        weights = weights / denom
    else:
        weights = np.array([1.0], dtype=float)
    return weights

