# The hydrology model XAJ step by step
# Source timestamp: 2026-03-02 UTC (0)
# 参考河海大学新安江模型

"""
parameter:
kc - 蒸散发折算系数
ep - 潜在蒸散发量
wu - 上层土壤含水量
wl - 下层土壤含水量
wd - 深层土壤含水量
c - 深层蒸散发系数
b - 流域蓄水容量曲线指数
wum - 上层蓄水容量
wlm - 下层蓄水容量
wm - 流域蓄水容量(wum+wlm+wdm)
w - 总土壤含水量(wu+wl+wd)
imp - 不透水面比例
prec - 降水量
"""
def CalculateEvapSoilwRiver(kc, ep, wu, wl, wd, c, b, wum, wlm, wm, w, imp, prec):
    # 流域最大点蓄水容量、蒸发量、降水减蒸发计算
    wmm = (1 + b) * wm / (1 - imp)
    ek = ep * kc
    pe = prec - ek
    if abs(pe) < 0.001:
        pe = 0
    # 将真实降水量分成若干等份，逐份计算产流
    div = 5
    if pe > div:
        nd = int(pe / div) + 1
        ped = [pe / nd] * nd
    else:
        nd = 1
        ped = [pe / nd]

    rd = []
    # 降雨量大于蒸发量，产流
    if pe > 0:
        # 当前蓄水量
        if abs(w - wm) < 0.001:
            a = wmm
        else:
            a = wmm * (1 - (1 - w / wm) ** (1 / (1 + b)))
        # 分为nd段计算nd段产流
        r = 0
        peds = 0
        for ind in range(nd):
            a = a + ped[ind]
            peds = peds + ped[ind]
            rds = r
            if a < wmm:
                r = peds - (wm - w) + wm * (1 - a / wmm) ** (1 + b)
            else:
                r = peds - (wm - w)
            rd.append(r - rds)
        # 计算蒸发量
        eu = ek
        el = 0
        ed = 0
        # 计算土壤含水量
        if wu + pe - r > wum:
            if wu + pe - r - wum + wl > wlm:
                wu = wum
                wl = wlm
                wd = w + peds - r - wu - wl
            else:
                wl = wl + wu + pe - r - wum
                wu = wum
        else:
            wu = wu + pe - r
    # 降雨量小于蒸发量，不产流
    else:
        r = 0
        rd.append(r)
        if wu + pe >= 0:
            eu = ek
            ed = 0
            el = 0
            wu = wu + pe
        else:
            eu = wu + ek + pe
            wu = 0
            if wl > c * wlm:
                el = (ek - eu) * wl / wlm
                ed = 0
                wl = wl - el
            elif wl > c * (ek - eu):
                el = c * (ek - eu)
                ed = 0
                wl = wl - el
            else:
                el = wl
                ed = c * (ek - eu) - el
                wl = 0
                wd = wd - ed
                if wd < 0:
                    wd = 0
    et = eu + el + ed
    w = wu + wl + wd
    r_last = r
    return (et, eu, el, ed, w, wu, wl, wd, nd, ped, rd, r_last)

"""
IMP - 不透水面比例
SM - 自由水蓄水库的蓄水容量
EX - 曲线指数
KG - 地下水出流系数
KI - 壤中流出流系数
PED - 分段降水量
RD - 分段产流量
ND - 分段数
FR - 产流面积
S - 自由水蓄水库的蓄水深
"""
# 自由水蓄水库理论
def Divide3Source(IMP, SM, EX, KG, KI, PED, RD, ND, FR, S):
    PE = 0
    R = 0
    for iND1 in range(ND):
        PE = PE + PED[iND1]
        R = R + RD[iND1]
    # 无降雨补充
    if PE <= 0:
        RS = 0
        RG = S * KG * FR
        RI = S * KI * FR
        S = S * (1 - KG - KI)
    # 外界降雨补充
    else:
        # 计算分段出流系数
        KID = (1 - (1 - (KG + KI)) ** (1 / ND)) / (KG + KI)
        KGD = KID * KG
        KID = KID * KI
        RS = 0
        RI = 0
        RG = 0
        # 最大自由水蓄水量、外界补充降雨（考虑不透水）
        SMM = (1 + EX) * SM
        RB = IMP * PE
        for iND2 in range(ND):
            # 计算分段系数
            TD = RD[iND2] - IMP * PED[iND2]
            X = FR
            FR = TD / PED[iND2]
            FR = max(1e-05, FR)
            S = X * S / FR
            RS_Adjust = 0
            if S > SM:
                RS_Adjust = (S - SM) * FR
                S = SM
            # 蓄水容量
            AU = SMM * (1 - (1 - S / SM) ** (1 / (1 + EX)))
            if AU + PED[iND2] < SMM:
                RSD = (PED[iND2] - SM + S + SM * (1 - (PED[iND2] + AU) / SMM) ** (1 + EX)) * FR
            else:
                RSD = (PED[iND2] + S - SM) * FR
            if RSD < 0:
                RSD = 0
            RS = RS + RSD + RS_Adjust
            S = S + PED[iND2] - RSD / FR
            RID = S * KID * FR
            RI = RI + RID
            RGD = S * KGD * FR
            RG = RG + RGD
            S = S + PED[iND2] - (RID + RGD) / FR
        RS = RS + RB
    return (RS, RI, RG, FR, S)

# 坡面汇流
def hsRouting(CG, CI, RS, RI, RG, CP, QI, QG):
    QS = RS * CP
    QI = QI * CI + RI * (1 - CI) * CP
    QG = QG * CG + RG * (1 - CG) * CP
    return (QS, QI, QG)

# 河道汇流（滞后模型）
# Q(t)=CS×Q(t−1)+(1−CS)×QR(t−L)
def Chrouting(CS, LAG, QS, QI, QG, QS_CS, QI_CS, QG_CS):
    QS_CS = QS_CS * CS + QS * (1 - CS)
    QI_CS = QI_CS * CS + QI * (1 - CS)
    QG_CS = QG_CS * CS + QG * (1 - CS)
    return (QS_CS, QI_CS, QG_CS)

# 马斯京跟模型
# (I1+I2)deltaT/2-(O1+O2)deltaT/2=W2-W1
# W=K[X*I+(1-X)*O]
# KE=K/N; XE=1/2-N(1-2X)/2; N=时间步数,K=deleteT
def Muskingum(dp, KE, XE, dt, O2, QXE):
    tempmp = dp + 1
    # 单位h
    t = dt / 3600
    C0 = (0.5 * t - KE * XE) / (KE - KE * XE + 0.5 * t)
    C1 = (KE * XE + 0.5 * t) / (KE - KE * XE + 0.5 * t)
    C2 = (KE - KE * XE - 0.5 * t) / (KE - KE * XE + 0.5 * t)
    if tempmp == 1:
        QXE[tempmp - 1] = O2
        return (O2, QXE)
    for itm in range(2, tempmp + 1):
        itm = itm - 1
        I2 = O2
        I1 = QXE[itm - 1]
        O1 = QXE[itm]
        QXE[itm - 1] = O2
        O2 = C0 * I2 + C1 * I1 + C2 * O1
    QXE[tempmp - 1] = O2
    return (O2, QXE)