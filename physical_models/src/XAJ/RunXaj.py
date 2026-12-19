# Read data and run XAJ model
# Source timestamp: 2026-03-02 UTC (0)

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.metrics import mean_squared_error

from pandas import read_csv, date_range, DataFrame
from numpy import array, zeros, tile, reshape
from datetime import datetime, timedelta
from .XajModel import *
from util.metrics import CalculateIndex
from traceback import print_exc

work_dir = str(__import__("pathlib").Path(__file__).resolve().parents[1])
forcing_file = work_dir + '/data/xajdata.xlsx'
param_file = work_dir + '/data/params.xlsx'
Result_Dir = work_dir + '/Results/'
ini_p = 0.2
maxdp = 5
op=True

NZONE = 1
# START_DATE="20170101"
# END_DATE="20191231" 
# WINDOWS = [
#     ("20200415", "20201015"),
#     ("20210415", "20211015"),
# ]
WINDOWS = [
    # ("20170415", "20171015"),
    # ("20180415", "20181015"),
    # ("20190415", "20191015"),
    # ("20171016", "20180414"),
    # ("20181016", "20190414"),
    # ("20191016", "20200414"),
    # ("20201016", "20210414"),
    # ("20170101", "20211231"),
    ("20210101", "20211231"),
]
# WINDOWS = [
#     ("20170101", "20211231"),
# ]
# START_DATE="20200101"
# END_DATE="20211231"
DT = 86400

# 流域基本参数
AREA = 9007.0        # 流域面积 (km²)
DP = 3               # 分段马斯京根分段数


# 读取输入数据
def ReadForcings(forcing_file,sheet='Sheet'):
    # print('==============================Load the required Input Forcings=============================')
    # print('格式如下:Date,Flow,ET0,Prec1,Prec2,...')
    data = pd.read_excel(forcing_file,sheet_name=sheet)

    date_col = 'Date'
    if date_col:
        dates = pd.to_datetime(data[date_col]).dt.normalize()
    else:
        dates = None

    flow = np.array(data['Flow'], dtype=float)
    Evapo = np.array(data['ET0'], dtype=float)
    # 分子流域会有多列降雨
    Prec = data.iloc[:, 3:]
    Prec = np.array(Prec, dtype=float)
    # Prec= np.array(data['Precip'], dtype=float)
    return Prec, Evapo, flow, dates

# 手动定义新安江模型参数
def XajParams():
    """
    新安江模型参数定义
    参数:
        with_range: True返回参数范围，False返回默认值
    """
    print('==================================新安江模型参数定义=================================')
    # XAJ 主流程按分区数组取值（例如 p_kc[izone]），即使单分区也要返回长度为 NZONE 的数组
    # 4-9汛期参数
    # params = {
    #     'KC': np.full(NZONE, 1.0775),   # 蒸散发折算系数
    #     'WM': np.full(NZONE, 176.9141),  # 平均张力水容量 (mm)
    #     'WUM': np.full(NZONE, 25.0684), # 上层张力水容量 (mm)
    #     'WLM': np.full(NZONE, 96.2502), # 下层张力水容量 (mm)
    #     'B': np.full(NZONE, 0.499),    # 蓄水容量曲线指数
    #     'C': np.full(NZONE, 0.2),    # 深层蒸散发系数
    #     'IMP': np.full(NZONE, 0.0998),  # 不透水面积比例
    #     'SM': np.full(NZONE, 9.7169),  # 表层自由水容量 (mm)
    #     'EX': np.full(NZONE, 1.914),   # 自由水容量曲线指数
    #     'KG': np.full(NZONE, 0.5),   # 地下水出流系数
    #     'KI': np.full(NZONE, 0.5),   # 壤中流出流系数
    #     'CG': np.full(NZONE, 0.9821),   # 地下水消退系数
    #     'CI': np.full(NZONE, 0.6084),   # 壤中流消退系数
    #     'CS': np.full(NZONE, 0.2704),   # 河网蓄水消退系数
    #     'LAG': np.full(NZONE, 0),         # 滞后时间 (h)
    #     'KE': np.full(NZONE, 4.844),   # 马斯京根K值 (h)
    #     'XE': np.full(NZONE, 0.1234),   # 马斯京根X值
    # }
    # 4-10汛期参数
    # params = {'KC': np.full(NZONE, 1.1835), 'WM': np.full(NZONE, 114.9659), 'WUM': np.full(NZONE, 29.3844), 'WLM': np.full(NZONE, 86.2848), 'B': np.full(NZONE, 0.4988), 'C': np.full(NZONE, 0.1577), 'IMP': np.full(NZONE, 0.0988), 'SM': np.full(NZONE, 49.8803), 'EX': np.full(NZONE, 1.9907), 'KG': np.full(NZONE, 0.5), 'KI': np.full(NZONE, 0.5), 'CG': np.full(NZONE, 0.9859), 'CI': np.full(NZONE, 0.7995), 'CS': np.full(NZONE, 0.3435), 'LAG': np.full(NZONE, 0), 'KE': np.full(NZONE, 4.9986), 'XE': np.full(NZONE, 0.3945)}
    # 4-10非汛期参数
    # params = {'KC': np.full(NZONE, 1.1976), 'WM': np.full(NZONE, 199.8734), 'WUM': np.full(NZONE, 12.1508), 'WLM': np.full(NZONE, 85.4747), 'B': np.full(NZONE, 0.4979), 'C': np.full(NZONE, 0.167), 'IMP': np.full(NZONE, 0.0813), 'SM': np.full(NZONE, 49.7601), 'EX': np.full(NZONE, 1.2185), 'KG': np.full(NZONE, 0.5), 'KI': np.full(NZONE, 0.5), 'CG': np.full(NZONE, 0.99), 'CI': np full(NZONE, 0.7999), 'CS': np full(NZONE, 0.2349), 'LAG': np full(NZONE, 1), 'KE': np full(NZONE, 1.105), 'XE': np full(NZONE, 0.2556)}
    # 4-9非汛期参数
    # params = {'KC': np.full(NZONE, 0.9286), 'WM': np.full(NZONE, 195.0032), 'WUM': np full(NZONE, 29.4927), 'WLM': np full(NZONE, 67.0834), 'B': np full(NZONE, 极小值)，'C'：np full(Nzone，极小值)，'IMP'：np full(nzone，极小值)，'SM'：np full(nzone，极小值)，'EX'：np full(nzone，极小值)，'KG'：np full(nzone，极小值)，'KI'：np full(nzone，极小值)，'CG'：np full(nzone，极小值)，'CI'：np full(nzone，极小值)，'CS'：np full(nzone，极小值)，'LAG'：np full(nzone，极小值)，'KE'：np full(nzone，极小值)，'XE'：np full(nzone，极小值)}
    return params
# 读取文件内参数
def ReadParam(param_file,sheet='param'):
    # print('==================================Load the required parameters=================================')
    Initial_Parms = pd.read_excel(param_file, sheet_name=sheet)

    param_dict = {}
    for col in Initial_Parms.columns:
        param_dict[col] = Initial_Parms[col].to_numpy()

    if 'IMP' in param_dict:
        param_dict['IMP'] = np.minimum(param_dict['IMP'], 0.5)
    if 'LAG' in param_dict:
        param_dict['LAG'] = param_dict['LAG'].astype(int)
    if all(k in param_dict for k in ('WM', 'WUM', 'WLM')):
        param_dict['WDM'] = param_dict['WM'] - param_dict['WUM'] - param_dict['WLM']

    keys = list(param_dict.keys())
    for k in keys:
        ku = k.upper()
        if ku not in param_dict:
            param_dict[ku] = param_dict[k]

    return param_dict

def XAJ(params, START_DATE, END_DATE):
    p_kc, p_b, p_c, p_imp, p_wm, p_wum, p_wlm, p_sm, p_ex, p_kg, p_ki, p_cg, p_ci, p_cs, p_lag, p_ke, p_xe=\
            params['KC'],params['B'],params['C'],params['IMP'],params['WM'],params['WUM'],\
                params['WLM'],params['SM'],params['EX'],params['KG'],params['KI'],\
                    params['CG'],params['CI'],params['CS'],params['LAG'],params['KE'],params['XE']
    p_wdm = p_wm - p_wum - p_wlm
    if DT != 86400:
        bb1 = p_ki + p_kg
        bb2 = p_ki / p_kg
        p_kg = (1 - (1 - bb1) ** (DT / 86400)) / (1 + bb2)
        p_ki = p_kg * bb2
        p_ci = p_ci ** (DT / 86400)
        p_cg = p_cg ** (DT / 86400)

    cp = 1000 * AREA / DT
    all_qg = []
    all_qig = []
    all_qsig = []

    start_date = datetime.strptime(START_DATE, '%Y%m%d')
    end_date = datetime.strptime(END_DATE, '%Y%m%d')
    Prec, Evapo, flow, dates = ReadForcings(forcing_file)
    date_justification = date_range(start_date, end_date, freq='d')

    if dates is not None:
        mask = (dates>=date_justification.min()) & (dates<=date_justification.max())
        Prec = Prec[mask]
        Evapo = Evapo[mask]
        flow = flow[mask]
        dates = dates[mask]
        modeling_date_range = dates.dt.strftime('%Y-%m-%d').to_numpy()
        NSTEP = len(dates)
        date_justification = dates
    else:
        modeling_date_range = date_justification.strftime('%Y-%m-%d').to_numpy()
        NSTEP = min(len(date_justification), len(Prec), len(flow))
        date_justification = date_justification[:NSTEP]
        modeling_date_range = modeling_date_range[:NSTEP]
        Prec = Prec[:NSTEP]
        Evapo = Evapo[:NSTEP]
        flow = flow[:NSTEP]
    
    wu = ini_p * p_wum
    wl = ini_p * p_wlm
    wd = ini_p * p_wdm
    s, fr, qs, qi, qg, qs_cs, qi_cs, qg_cs, W_nzone, WU_nzone, WL_nzone, WD_nzone,\
          FR_nzone, S_nzone, QS_nzone, QI_nzone, QG_nzone, QS_CS_nzone, QI_CS_nzone,\
              QG_CS_nzone = [np.zeros(NZONE) for _ in range(20)]
    
    w = wu + wl + wd
    qs_lag = reshape(tile(zeros(NZONE), NSTEP + p_lag[0]), (NSTEP + p_lag[0], NZONE))
    qi_lag = reshape(tile(zeros(NZONE), NSTEP + p_lag[0]), (NSTEP + p_lag[0], NZONE))
    qg_lag = reshape(tile(zeros(NZONE), NSTEP + p_lag[0]), (NSTEP + p_lag[0], NZONE))
    qs_lag = array(qs_lag).T
    qi_lag = array(qi_lag).T
    qg_lag = array(qg_lag).T

    # Muskingum state arrays sized by maxdp (>= max DP + 1)
    qxs_ini_nzone, qxi_ini_nzone, qxg_ini_nzone, qxs_nzone, qxi_nzone, qxg_nzone\
        = [reshape(tile(zeros(NZONE), maxdp), (maxdp, NZONE)).T for _ in range(6)]

    all_et_output = []
    all_runoff_yield = []
    all_wu_output = []
    all_wl_output = []
    all_wd_output = []
    # print('======================================Start Simulation=====================================')
    for itime in range(NSTEP):
        et_output = []
        runoff_yield_output = []
        # print('模拟时间:', date_justification[itime])
        rs = zeros(NZONE)
        rg = zeros(NZONE)
        ri = zeros(NZONE)
        qsz = 0
        qiz = 0
        qgz = 0
        for izone in range(NZONE):
            prec_i = Prec[itime][izone]
            evapo_i = Evapo[itime]
            KC_i = p_kc[izone]
            WLM_i = p_wlm[izone]
            C_i = p_c[izone]
            IMP_i = p_imp[izone]
            B_i = p_b[izone]
            WUM_i = p_wum[izone]
            WM_i = p_wm[izone]
            if itime < 1:
                W_ini_i = w[izone]
                WU_ini_i = wu[izone]
                WL_ini_i = wl[izone]
                WD_ini_i = wd[izone]
            else:
                W_ini_i = W_nzone[izone]
                WU_ini_i = WU_nzone[izone]
                WL_ini_i = WL_nzone[izone]
                WD_ini_i = WD_nzone[izone]
            ET_i, EU_i, EL_i, ED_i, W_i, WU_i, WL_i, WD_i, ND_i, PED_i, RD_i, R_Yield_i = CalculateEvapSoilwRiver(KC_i, evapo_i, WU_ini_i, WL_ini_i, WD_ini_i, C_i, B_i, WUM_i, WLM_i, WM_i, W_ini_i, IMP_i, prec_i)
            et_output.append(ET_i)
            runoff_yield_output.append(R_Yield_i)
            W_nzone[izone] = W_i
            WU_nzone[izone] = WU_i
            WL_nzone[izone] = WL_i
            WD_nzone[izone] = WD_i
            SM_i = p_sm[izone]
            EX_i = p_ex[izone]
            KG_i = p_kg[izone]
            KI_i = p_ki[izone]
            if itime < 1:
                FR_ini_i = fr[izone]
                S_ini_i = s[izone]
            else:
                FR_ini_i = FR_nzone[izone]
                S_ini_i = S_nzone[izone]
            RS_i, RI_i, RG_i, FR_i, S_i = Divide3Source(IMP_i, SM_i, EX_i, KG_i, KI_i, PED_i, RD_i, ND_i, FR_ini_i, S_ini_i)
            FR_nzone[izone] = FR_i
            S_nzone[izone] = S_i
            CG_i = p_cg[izone]
            CI_i = p_ci[izone]
            CP_i = cp
            if itime < 1:
                QI_ini_i = qi[izone]
                QG_ini_i = qg[izone]
            else:
                QI_ini_i = QI_nzone[izone]
                QG_ini_i = QG_nzone[izone]
            QS_i, QI_i, QG_i = hsRouting(CG_i, CI_i, RS_i, RI_i, RG_i, CP_i, QI_ini_i, QG_ini_i)
            QS_nzone[izone] = QS_i
            QI_nzone[izone] = QI_i
            QG_nzone[izone] = QG_i
            CS_i = p_cs[izone]
            LAG_i = p_lag[izone]
            if itime < 1:
                QS_CS_ini_i = qs_cs[izone]
                QI_CS_ini_i = qi_cs[izone]
                QG_CS_ini_i = qg_cs[izone]
            else:
                QS_CS_ini_i = QS_CS_nzone[izone]
                QI_CS_ini_i = QI_CS_nzone[izone]
                QG_CS_ini_i = QG_CS_nzone[izone]
            QS_CS_i, QI_CS_i, QG_CS_i = Chrouting(CS_i, LAG_i, QS_i, QI_i, QG_i, QS_CS_ini_i, QI_CS_ini_i, QG_CS_ini_i)
            QS_CS_nzone[izone] = QS_CS_i
            QI_CS_nzone[izone] = QI_CS_i
            QG_CS_nzone[izone] = QG_CS_i
            lag = p_lag[izone]
            dp_i = DP
            # dp_i = DP[izone]
            KE_i = p_ke[izone]
            XE_i = p_xe[izone]
            qs_lag[izone][itime + lag] = QS_CS_i
            qi_lag[izone][itime + lag] = QI_CS_i
            qg_lag[izone][itime + lag] = QG_CS_i
            qss_ini_i = qs_lag[izone][itime]
            qii_ini_i = qi_lag[izone][itime]
            qgg_ini_i = qg_lag[izone][itime]
            qsig_i = qss_ini_i + qii_ini_i + qgg_ini_i
            if itime < 1:
                qxs_ini = qxs_ini_nzone[izone]
                qxi_ini = qxi_ini_nzone[izone]
                qxg_ini = qxg_ini_nzone[izone]
            else:
                qxs_ini = qxs_nzone[izone]
                qxi_ini = qxi_nzone[izone]
                qxg_ini = qxg_nzone[izone]
            qss_i, qxs = Muskingum(dp_i, KE_i, XE_i, DT, qss_ini_i, qxs_ini)
            qii_i, qxi = Muskingum(dp_i, KE_i, XE_i, DT, qii_ini_i, qxi_ini)
            qgg_i, qxg = Muskingum(dp_i, KE_i, XE_i, DT, qgg_ini_i, qxg_ini)
            qxs_nzone[izone] = qxs
            qxi_nzone[izone] = qxi
            qxg_nzone[izone] = qxg
            qsz = qsz + qss_i
            qiz = qiz + qii_i
            qgz = qgz + qgg_i
        all_et_output.append(et_output)
        all_runoff_yield.append(runoff_yield_output)
        all_wu_output.append(WU_nzone)
        all_wl_output.append(WL_nzone)
        all_wd_output.append(WD_nzone)
        sum_qg = qgz
        sum_qig = qgz + qiz
        sum_qsig = qgz + qiz + qsz
        all_qg.append(sum_qg)
        all_qig.append(sum_qig)
        all_qsig.append(sum_qsig)
    # print('=============================Simulation has been completed=============================')

    flow_np = np.array(flow, dtype=float).reshape(-1)
    qsig_np = np.array(all_qsig, dtype=float).reshape(-1)
    return modeling_date_range, flow_np, qsig_np
    # print('=============================Simulation results have been output=============================')

if __name__ == '__main__':
    # params = XajParams()
    params = ReadParam(param_file, sheet='xajx')
    for idx, (start_date, end_date) in enumerate(WINDOWS, start=1):
        print(f"\n===== Window {idx}/{len(WINDOWS)}: {start_date} ~ {end_date} =====")
        modeling_date_range, flow_np, qsig_np = XAJ(params, start_date, end_date)
        print('Start to output streamflow results...')
        qsig_df = DataFrame(qsig_np, columns=['streamflow'])
        qsig_df.insert(0, 'Date', modeling_date_range)
        qsig_df.insert(1, 'Flow', flow_np)
        qsig_df.to_csv(Result_Dir + '/streamflow.csv', index=False)
        print('Streamflow results output completed')
        metrics = CalculateIndex(flow_np, qsig_np)
        print(f"Samples: {len(modeling_date_range)}")
        print("Simulation metrics:")
        for key, value in metrics.items():
            print(f"{key}: {value}")