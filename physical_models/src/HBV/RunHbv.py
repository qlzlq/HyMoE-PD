import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_squared_error
from pandas import read_csv, date_range, DataFrame
from datetime import datetime, timedelta
from traceback import print_exc

from .HbvModel import *
from util.metrics import CalculateIndex

work_dir = str(__import__("pathlib").Path(__file__).resolve().parents[1])
forcing_file = os.path.join(work_dir, "data/hbvdata.xlsx")
param_file = os.path.join(work_dir, 'data/params.xlsx')
Result_Dir = os.path.join(work_dir, "Results")

# START_DATE = "20211016"
# END_DATE = "20220414"
WINDOWS = [
    # ("20170415", "20171015"),
    # ("20180415", "20181015"),
    # ("20190415", "20191015"),
    # ("20200415", "20201015"),
    # ("20210415", "20211015"),
    # ("20171016", "20180414"),
    # ("20181016", "20190414"),
    # ("20191016", "20200414"),
    # ("20201016", "20210414"),
    ("20170101", "20211231"),
    # ("20210101", "20211231"),
]
AREA = 9007.0  # 流域面积 (km^2)
DT = 86400  # 时间步长 (秒)
U = 1000 * AREA / DT
routing = 1  # 是否进行河道路由：0-不进行，1-进行


# 手动定义HBV模型参数
def HbvParams():
    """
    HBV模型参数定义
    ## PARAMETERS
    FC    <- pars[1]  #Max soil moisture storage, field capacity
    beta  <- pars[2]  #Shape coefficient governing fate of water input to soil moisture storag  
    LP    <- pars[3]  #Threshold for reduction of evap
    SFCF  <- pars[4]  #Snowfall correction factor
    TT    <- pars[5]  #Threshold temperature
    CFMAX <- pars[6]  #Degree-day factor
    CFR   <- 0.05     #Usually FIXED  Refreezing coefficient (use default value of 0.05)
    CWH   <- 0.1      #Usually FIXED  Water holding capacity (use default value of 0.1)
    k0    <- pars[7]  #Recession constant (upper storage, near surface)
    k1    <- pars[8]  #Recession constant (upper storage)
    k2    <- pars[9]  #Recession constant (lower storage)
    UZL   <- pars[10] #Threshold for shallow storage
    PERC  <- pars[11] #Percolation, max flow from upper to lower storage
    MAXBAS<- pars[12] 
    """
    print('==================================HBV模型参数定义=================================')
    # 这里使用单流域标量参数，后续会通过 float(params[...]) 读取。
    # 4-9汛期参数
    # params = {
    #     'SFCF': 1.049562,
    #     'TT': 0.859658,
    #     'CFMAX': 5.68457,
    #     'FC': 136.027351,
    #     'beta': 0.926267,
    #     'LP': 0.990217,
    #     'k0': 0.880911,
    #     'k1': 0.299957,
    #     'k2': 0.068575,
    #     'UZL': 81.388177,
    #     'PERC': 8.156683,
    #     'MAXBAS': 2.918583,
    # }
    # 4-9非汛期参数
    # params = {'SFCF': 1.228209, 'TT': 0.727339, 'CFMAX': 5.027354, 'FC': 345.743362, 'beta': 2.359076, 'LP': 0.99959, 'k0': 0.31038, 'k1': 0.250401, 'k2': 0.099316, 'UZL': 79.44442, 'PERC': 2.479361, 'MAXBAS': 3.081758}
    # 4-10汛期参数
    # params = {'SFCF': 1.230437, 'TT': 0.969521, 'CFMAX': 2.327296, 'FC': 203.442346, 'beta': 0.805553, 'LP': 0.89487, 'k0': 0.289528, 'k1': 0.042535, 'k2': 0.08765, 'UZL': 89.103192, 'PERC': 1.063439, 'MAXBAS': 2.894357}
    # 4-10非汛期参数
    params = {'SFCF': 1.023078, 'TT': -0.540643, 'CFMAX': 2.462105, 'FC': 450.343639, 'beta': 2.676354, 'LP': 0.9184, 'k0': 0.287726, 'k1': 0.018796, 'k2': 0.065048, 'UZL': 82.746365, 'PERC': 0.313864, 'MAXBAS': 2.726499}
    return params

def ReadParam(param_file,sheet='param'):
    # print('==================================Load the required parameters=================================')
    Initial_Parms = pd.read_excel(param_file, sheet_name=sheet)

    param_dict = {}
    for col in Initial_Parms.columns:
        param_dict[col] = Initial_Parms[col].to_numpy()

    keys = list(param_dict.keys())
    for k in keys:
        ku = k.upper()
        if ku not in param_dict:
            param_dict[ku] = param_dict[k]

    return param_dict

# 读取输入数据
def ReadForcings(forcing_file,sheet='Sheet'):
    # print('==============================Load the required Input Forcings=============================')
    # print('格式如下:Date,Flow,Temp,ET0,Prec1,Prec2,...')
    data = pd.read_excel(forcing_file,sheet_name=sheet)

    date_col = 'Date'
    if date_col:
        dates = pd.to_datetime(data[date_col]).dt.normalize()
    else:
        dates = None

    flow = np.array(data['Flow'], dtype=float)
    Temp = np.array(data['Temp'], dtype=float)
    PET = np.array(data['ET0'], dtype=float)
    # 分子流域会有多列降雨
    Prec = data.iloc[:, 4:]
    Prec = np.array(Prec, dtype=float)
    # Prec= np.array(data['prec'], dtype=float)
    return Prec, Temp, PET, flow, dates

# HBV
def HBV(routing, params, START_DATE, END_DATE):
    """Run HBV model.

    Parameters
    ----------
    pars : Sequence[float]
        Model parameters in this order:
        [FC, beta, LP, SFCF, TT, CFMAX, k0, k1, k2, UZL, PERC, MAXBAS]
    P : Sequence[float]
        Daily precipitation time series (mm/d).
    Temp : Sequence[float]
        Daily mean temperature time series (deg C).
    PET : Sequence[float]
        Daily potential evapotranspiration time series (mm/d).
    routing : int
        1 to apply triangular routing; 0 for no routing.

    Returns
    -------
    pandas.DataFrame
        Columns: q, qs, qi, qb, Storage, SWE, AET, SF, S1, S2, soil, w.
    """

    if len(params) < 12:
        raise ValueError("pars must contain at least 12 parameters")
    # 截取时间段
    start_date = datetime.strptime(START_DATE, '%Y%m%d')
    end_date = datetime.strptime(END_DATE, '%Y%m%d')
    Prec, Temp, PET, flow, dates = ReadForcings(forcing_file)
    date_justification = date_range(start_date, end_date, freq='d')

    if dates is not None:
        mask = (dates>=date_justification.min()) & (dates<=date_justification.max())
        Prec = Prec[mask]
        Temp = Temp[mask]
        PET = PET[mask]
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
        Temp = Temp[:NSTEP]
        PET = PET[:NSTEP]
        flow = flow[:NSTEP]

    Precip = np.asarray(Prec, dtype=float).flatten()
    Temp = np.asarray(Temp, dtype=float).flatten()
    PET = np.asarray(PET, dtype=float).flatten()
    flow = np.asarray(flow, dtype=float).flatten()

    SFCF = float(params["SFCF"])
    TT = float(params["TT"])
    CFMAX = float(params["CFMAX"])
    FC = float(params["FC"])
    beta = float(params["beta"])
    LP = float(params["LP"])
    k0 = float(params["k0"])
    k1 = float(params["k1"])
    k2 = float(params["k2"])
    UZL = float(params["UZL"])
    PERC = float(params["PERC"])
    MAXBAS = float(params["MAXBAS"])

    DF0 = SnowRoutine(Precip, Temp, SFCF, TT, CFMAX)
    INC = DF0['INC'].values
    SPn = DF0['SP'].values
    WCn = DF0['WC'].values

    DF1 = SoilMoistureRoutine(PET, INC, SPn, WCn, FC, beta, LP)
    R = DF1['R'].values
    soil = DF1['soil'].values

    DF2 = ResponseRoutine(R, soil, routing, k0, k1, k2, UZL, PERC, MAXBAS)
    sig = DF2['q'].values
    qsig = sig * U

    # print("INC:", DF0['INC'].values[:10])
    # print("R:", DF1['R'].values[:10])

    flow_np = np.array(flow, dtype=float).reshape(-1)
    qsig_np = np.array(qsig, dtype=float).reshape(-1)


    return modeling_date_range, flow_np, qsig_np


    
if __name__ == '__main__':
    routing = 1  # 是否进行河道路由：0-不进行，1-进行
    # params = HbvParams()
    params = ReadParam(param_file,sheet='hbvx')
    for idx, (start_date, end_date) in enumerate(WINDOWS, start=1):
        print(f"\n===== Window {idx}/{len(WINDOWS)}: {start_date} ~ {end_date} =====")
        modeling_date_range, flow_np, qsig_np = HBV(routing, params, start_date, end_date)
        print('Start to output streamflow results...')
        qsig_df = DataFrame(qsig_np, columns=['streamflow'])
        qsig_df.insert(0, 'Date', modeling_date_range)
        qsig_df.insert(1, 'Flow', flow_np)
        qsig_df.to_csv(Result_Dir + '/hbvx-streamflow.csv', index=False)
        print('Streamflow results output completed')
        metrics = CalculateIndex(flow_np, qsig_np)
        print(f"Samples: {len(modeling_date_range)}")
        print("Simulation metrics:")
        for key, value in metrics.items():
            print(f"{key}: {value}")
    # HBV(routing, params, START_DATE, END_DATE)
