import os, argparse, joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm
tqdm.pandas()
import time
import pickle
import warnings
warnings.filterwarnings('ignore')

# 데이터셋 로드 함수
def load_dataset(path):
    try:
        df = pd.read_csv(path, encoding="utf-8")
        return df
    except Exception as ex:
        print(ex)

# A5-1 검사 종류별 횟수 유효성 검사
def count_no_change(x):
    counts = [0, 0, 0, 0]
    for i in np.fromstring(x, sep=","):
        counts[int(i) - 1] += 1
    return counts[0], counts[1], counts[2], counts[3]

# A9-5 최대 검사 횟수 32로 조정
def adjust_B9_5_limit(x):
    if x > 32:
        return 32
    return x

# A10-5 최대 검사 횟수 32로 조정
def adjust_B10_5_limit(x):
    if x > 52:
        return 52
    return x

"""
데이터 전처리 유틸 함수
"""
# Age 피처 숫자로 변환. 예시: 60b -> 65, 30a -> 30
def convert_age(val):
    if pd.isna(val): return np.nan
    try:
        base = int(str(val)[:-1])
        return base if str(val)[-1] == "a" else base + 5
    except:
        return np.nan

# TestDate 피처. 예시: 202210 -> 2022, 10 분리해서 반환
def split_testdate(val):
    try:
        v = int(val)
        return v // 100, v % 100
    except:
        return np.nan, np.nan

# 각 행의 특정 Series 평균 계산
def seq_mean(series):
    return series.fillna("").progress_apply(
        lambda x: np.fromstring(x, sep=",").mean() if x else np.nan
    )

# 각 행의 특정 Series 표준편차 계산
def seq_std(series):
    return series.fillna("").progress_apply(
        lambda x: np.fromstring(x, sep=",").std() if x else np.nan
    )

def seq_rate(series, target="1"):
    return series.fillna("").progress_apply(
        lambda x: str(x).split(",").count(target) / len(x.split(",")) if x else np.nan
    )

def masked_mean_from_csv_series(cond_series, val_series, mask_val):
    cond_df = cond_series.fillna("").str.split(",", expand=True).replace("", np.nan)
    val_df  = val_series.fillna("").str.split(",", expand=True).replace("", np.nan)
    cond_arr = cond_df.to_numpy(dtype=float)
    val_arr  = val_df.to_numpy(dtype=float)
    mask = (cond_arr == mask_val)
    with np.errstate(invalid="ignore"):
        sums = np.nansum(np.where(mask, val_arr, np.nan), axis=1)
        counts = np.sum(mask, axis=1)
        out = sums / np.where(counts==0, np.nan, counts)
    return pd.Series(out, index=cond_series.index)

def masked_mean_in_set_series(cond_series, val_series, mask_set):
    cond_df = cond_series.fillna("").str.split(",", expand=True).replace("", np.nan)
    val_df  = val_series.fillna("").str.split(",", expand=True).replace("", np.nan)
    cond_arr = cond_df.to_numpy(dtype=float)
    val_arr  = val_df.to_numpy(dtype=float)
    mask = np.isin(cond_arr, list(mask_set))
    with np.errstate(invalid="ignore"):
        sums = np.nansum(np.where(mask, val_arr, np.nan), axis=1)
        counts = np.sum(mask, axis=1)
        out = sums / np.where(counts == 0, np.nan, counts)
    return pd.Series(out, index=cond_series.index)

def masked_std_from_csv_series(cond_series, val_series, mask_val, ddof=0):
    """
    조건 시리즈에서 mask_val과 일치하는 위치의 값들의 표준편차를 계산
    
    Parameters:
    -----------
    cond_series : pd.Series
        쉼표로 구분된 조건 값들 (예: "1,2,3")
    val_series : pd.Series
        쉼표로 구분된 실제 값들 (예: "10,20,30")
    mask_val : float
        조건으로 사용할 값
    ddof : int, default=0
        자유도 (0=모표준편차, 1=표본표준편차)
    
    Returns:
    --------
    pd.Series : 각 행의 표준편차
    """
    cond_df = cond_series.fillna("").str.split(",", expand=True).replace("", np.nan)
    val_df  = val_series.fillna("").str.split(",", expand=True).replace("", np.nan)
    cond_arr = cond_df.to_numpy(dtype=float)
    val_arr  = val_df.to_numpy(dtype=float)
    mask = (cond_arr == mask_val)
    
    with np.errstate(invalid="ignore", divide="ignore"):
        # 마스크된 값들만 선택
        masked_vals = np.where(mask, val_arr, np.nan)
        
        # 평균 계산
        counts = np.sum(mask, axis=1)
        means = np.nansum(masked_vals, axis=1) / np.where(counts==0, np.nan, counts)
        
        # 표준편차 계산
        # (값 - 평균)^2의 합
        means_expanded = means[:, np.newaxis]  # 브로드캐스팅을 위해 차원 확장
        squared_diffs = (masked_vals - means_expanded) ** 2
        sum_squared_diffs = np.nansum(squared_diffs, axis=1)
        
        # 분모 조정 (ddof 적용)
        denominator = np.where(counts <= ddof, np.nan, counts - ddof)
        variance = sum_squared_diffs / denominator
        std = np.sqrt(variance)
    
    return pd.Series(std, index=cond_series.index)


def masked_std_in_set_series(cond_series, val_series, mask_set, ddof=0):
    """
    조건 시리즈에서 mask_set에 포함되는 위치의 값들의 표준편차를 계산
    
    Parameters:
    -----------
    cond_series : pd.Series
        쉼표로 구분된 조건 값들 (예: "1,2,3")
    val_series : pd.Series
        쉼표로 구분된 실제 값들 (예: "10,20,30")
    mask_set : set
        조건으로 사용할 값들의 집합 (예: {1, 2})
    ddof : int, default=0
        자유도 (0=모표준편차, 1=표본표준편차)
    
    Returns:
    --------
    pd.Series : 각 행의 표준편차
    """
    cond_df = cond_series.fillna("").str.split(",", expand=True).replace("", np.nan)
    val_df  = val_series.fillna("").str.split(",", expand=True).replace("", np.nan)
    cond_arr = cond_df.to_numpy(dtype=float)
    val_arr  = val_df.to_numpy(dtype=float)
    mask = np.isin(cond_arr, list(mask_set))
    
    with np.errstate(invalid="ignore", divide="ignore"):
        # 마스크된 값들만 선택
        masked_vals = np.where(mask, val_arr, np.nan)
        
        # 평균 계산
        counts = np.sum(mask, axis=1)
        means = np.nansum(masked_vals, axis=1) / np.where(counts==0, np.nan, counts)
        
        # 표준편차 계산
        means_expanded = means[:, np.newaxis]
        squared_diffs = (masked_vals - means_expanded) ** 2
        sum_squared_diffs = np.nansum(squared_diffs, axis=1)
        
        # 분모 조정 (ddof 적용)
        denominator = np.where(counts <= ddof, np.nan, counts - ddof)
        variance = sum_squared_diffs / denominator
        std = np.sqrt(variance)
    
    return pd.Series(std, index=cond_series.index)

def dfs_mean(current, max_depth, cond_arrs, val_arr, masks, result):
    if current == max_depth:
        with np.errstate(invalid="ignore"):
            sums = np.nansum(np.where(masks, val_arr, np.nan))
            counts = np.sum(masks)
            out = sums / np.where(counts==0, np.nan, counts)
        result.append(pd.Series(out))
        return
    for idx in np.unique(cond_arrs):
        current_masks = cond_arrs == idx
        final_mask = np.array([mask and masks[idx2] for idx2, mask in enumerate(current_masks)])
        dfs_mean(current + 1, max_depth, cond_arrs, val_arr, final_mask, result)

def dfs_rate(current, max_depth, cond_arrs, val_arr, masks, result, target=1):
    if current == max_depth:
        with np.errstate(invalid="ignore"):
            rate = len([i for i in val_arr[masks] if i == target])/ len(val_arr)
        result.append(rate)
        return
    for idx in np.unique(cond_arrs):
        current_masks = cond_arrs == idx
        final_mask = np.array([mask and masks[idx2] for idx2, mask in enumerate(current_masks)])
        dfs_rate(current + 1, max_depth, cond_arrs, val_arr, final_mask, result, target)

def masked_from_csv_all_series_dfs(df, columns, val_column, dfs, is_target=False, target=1):
    if (isinstance(columns, list)):
        cond_arrs = [(df[column].fillna("").str.split(",", expand=True).replace("", np.nan)).to_numpy(dtype=float) for column in columns]
    elif (isinstance(columns, str)):
        cond_arrs = (df[columns].fillna("").str.split(",", expand=True).replace("", np.nan)).to_numpy(dtype=float)
    else:
        raise TypeError("columns 매개변수에는 문자열, 혹은 문자열 리스트로 이루어져야 합니다.")
    val_arr = (df[val_column].fillna("").str.split(",", expand=True).replace("", np.nan)).to_numpy(dtype=float)
    result = []
    for idx, arr in enumerate(cond_arrs):
        tmp = []
        init_mask = list(map(lambda x: True, val_arr[idx]))
        max_depth = 1 if isinstance(columns, str) else len(columns)
        if is_target:
            dfs(0, max_depth, arr, val_arr[idx], init_mask, tmp, target)
        else:
            dfs(0, max_depth, arr, val_arr[idx], init_mask, tmp)
        result.append(pd.Series(tmp))
    return pd.DataFrame(result, index=df.index)

"""
A검사, B검사 데이터 전처리 클래스
"""
class Preprocessor:
    @staticmethod
    def common(df):
        post_df = df.copy()
        post_df["age"] = post_df["Age"].map(convert_age)
        ym = post_df["TestDate"].map(split_testdate)
        post_df["year"] = [y for y, m in ym]
        post_df["month"] = [m for y, m in ym]
        return post_df.drop(labels=['Age', 'TestDate'], axis=1)

    @staticmethod
    def A(df_A):
        post_df_A = df_A.copy()
        post_df_A = Preprocessor.common(post_df_A)
        
        # A1
        print("A1 전처리 진행")
        post_df_A['A1-resp-mean'] = seq_mean(post_df_A['A1-4'])
        post_df_A["A1-resp-left"]   = masked_mean_from_csv_series(post_df_A["A1-1"], post_df_A["A1-4"], 1)
        post_df_A["A1-resp-right"]  = masked_mean_from_csv_series(post_df_A["A1-1"], post_df_A["A1-4"], 2)
        post_df_A["A1-resp-slow"]   = masked_mean_from_csv_series(post_df_A["A1-2"], post_df_A["A1-4"], 1)
        post_df_A["A1-resp-fast"]   = masked_mean_from_csv_series(post_df_A["A1-2"], post_df_A["A1-4"], 3)
        post_df_A['A1-resp-side-diff'] = post_df_A['A1-resp-left'] - post_df_A['A1-resp-right']
        post_df_A['A1-resp-speed-diff'] = post_df_A['A1-resp-slow'] - post_df_A['A1-resp-fast']
        
        # A2
        print("A2 전처리 진행")
        post_df_A['A2-resp-mean-abs'] = seq_mean(post_df_A['A2-4'])
        post_df_A["A2-resp-cond1-diff"] = masked_mean_from_csv_series(post_df_A["A2-1"], post_df_A["A2-4"], 1) - \
                                    masked_mean_from_csv_series(post_df_A["A2-1"], post_df_A["A2-4"], 3)
        post_df_A["A2-resp-cond2-diff"] = masked_mean_from_csv_series(post_df_A["A2-2"], post_df_A["A2-4"], 1) - \
                                    masked_mean_from_csv_series(post_df_A["A2-2"], post_df_A["A2-4"], 3)

        # A3
        print("A3 전처리 진행")
        post_df_A['A3-resp-mean'] = seq_mean(post_df_A['A3-7'])
        post_df_A["A3_rt_size_diff"] = masked_mean_from_csv_series(post_df_A["A3-1"], post_df_A["A3-7"], 1) - \
                                   masked_mean_from_csv_series(post_df_A["A3-1"], post_df_A["A3-7"], 2)
        post_df_A["A3_rt_side_diff"] = masked_mean_from_csv_series(post_df_A["A3-3"], post_df_A["A3-7"], 1) - \
                                   masked_mean_from_csv_series(post_df_A["A3-3"], post_df_A["A3-7"], 2)
        
        # A4
        print("A4 전처리 진행")
        post_df_A['A4-resp-mean'] = seq_mean(post_df_A['A4-5'])
        
        # A5
        print("A5 전처리 진행")
        post_df_A['A5-ans-rate'] = seq_rate(post_df_A['A5-2'], target="1")
        
        # A6
        post_df_A['A6-ans-rate'] = post_df_A['A6-1'] / 14
        
        # A7
        post_df_A['A7-ans-rate'] = post_df_A['A7-1'] / 18
        
        print("A검사 전처리 모두 완료")
        
        # 필요한 특성만 선택
        keep_columns = ['A3-resp-mean', 'A4-resp-mean', 'A3_rt_side_diff', 'A3_rt_size_diff', 
                       'A2-resp-mean-abs', 'A2-resp-cond1-diff', 'A2-resp-cond2-diff', 'A1-resp-side-diff', 
                       'A1-resp-speed-diff', 'A9-2', 'A9-4', 'A1-resp-left', 'A1-resp-slow', 'A1-resp-mean', 
                       'A1-resp-right', 'A1-resp-fast', 'A7-ans-rate', 'A8-1', 'A9-1', 'A9-5', 'A6-ans-rate', 
                       'A5-ans-rate', 'age', 'A9-3']
        
        return post_df_A[keep_columns]
        
        
    @staticmethod
    def B(df_B):
        post_df_B = df_B.copy()
        post_df_B = Preprocessor.common(post_df_B)
        
        # B1
        print("B1 전처리 진행")
        post_df_B['B1-subject1-ans-rate'] = seq_rate(post_df_B['B1-1'])
        post_df_B['B1-subject2-ans-rate'] = seq_rate(post_df_B['B1-3'], target="1") + seq_rate(post_df_B['B1-3'], target="3")
        post_df_B['B1-resp-mean'] = seq_mean(post_df_B['B1-2'])
        post_df_B['B1-color-yes-resp-mean'] = masked_mean_from_csv_series(post_df_B['B1-3'], post_df_B['B1-2'], 1)
        
        # B2
        print("B2 전처리 진행")
        post_df_B['B2-subject1-ans-rate'] = seq_rate(post_df_B['B2-1'])
        post_df_B['B2-subject2-ans-rate'] = seq_rate(post_df_B['B2-3'], target="1") + seq_rate(post_df_B['B2-3'], target="3")
        post_df_B['B2-resp-mean'] = seq_mean(post_df_B['B2-2'])
        post_df_B['B2-color-yes-resp-mean'] = masked_mean_from_csv_series(post_df_B['B2-3'], post_df_B['B2-2'], 1)
        
        # B3
        print("B3 전처리 진행")
        post_df_B['B3-resp-mean'] = seq_mean(post_df_B['B3-2'])
        post_df_B['B3-yes-resp-mean'] = masked_mean_from_csv_series(post_df_B['B3-1'], post_df_B['B3-2'], 1)
        
        # B4
        print("B4 전처리 진행")
        post_df_B['B4-ans-rate'] = seq_rate(post_df_B['B4-1'], target="1") + seq_rate(post_df_B['B4-1'], target="3") + seq_rate(post_df_B['B4-1'], target="5")
        post_df_B['B4-con-ans-rate'] = seq_rate(post_df_B['B4-1'], target="1") / (seq_rate(post_df_B['B4-1'], target="1") + seq_rate(post_df_B['B4-1'], target="3"))
        post_df_B['B4-incon-ans-rate'] = (seq_rate(post_df_B['B4-1'], target="3") + seq_rate(post_df_B['B4-1'], target="5")) / (seq_rate(post_df_B['B4-1'], target="3") + seq_rate(post_df_B['B4-1'], target="4") + seq_rate(post_df_B['B4-1'], target="5") + seq_rate(post_df_B['B4-1'], target="6"))
        post_df_B['B4-con-yes-resp-mean'] = masked_mean_from_csv_series(post_df_B['B4-1'], post_df_B['B4-2'], 1)
        post_df_B['B4-con-no-resp-mean'] = masked_mean_from_csv_series(post_df_B['B4-1'], post_df_B['B4-2'], 2)
        post_df_B['B4-incon-yes-resp-mean'] = masked_mean_in_set_series(post_df_B['B4-1'], post_df_B['B4-2'], {3, 5})
        post_df_B['B4-incon-no-resp-mean'] = masked_mean_in_set_series(post_df_B['B4-1'], post_df_B['B4-2'], {4, 6})
        
        # B5
        print("B5 전처리 진행")
        post_df_B['B5-resp-mean'] = seq_mean(post_df_B['B5-2'])
        post_df_B['B5-yes-resp-mean'] = masked_mean_from_csv_series(post_df_B['B5-1'], post_df_B['B5-2'], 1)
        post_df_B['B5-no-resp-mean'] = masked_mean_from_csv_series(post_df_B['B5-1'], post_df_B['B5-2'], 2)
        post_df_B['B5-ans-rate'] = seq_rate(post_df_B['B5-1'])
        
        # B6
        print("B6 전처리 진행")
        post_df_B['B6-ans-rate'] = seq_rate(post_df_B['B6'])
        
        # B7
        print("B7 전처리 진행")
        post_df_B['B7-ans-rate'] = seq_rate(post_df_B['B7'])
        
        # B9
        print("B9 전처리 진행")
        post_df_B['B9-vis1-err-rate'] = post_df_B['B9-5'] / 32
        
        # B10
        print("B10 전처리 진행")
        post_df_B['B10-seven-hit-rate'] = post_df_B['B10-1'] / 20
        post_df_B['B10-no-seven-cr-rate'] = post_df_B['B10-4'] / 60
        post_df_B['B10-vis1-err-rate'] = post_df_B['B10-5'] / 52
        post_df_B['B10-vis2-resp-rate'] = post_df_B['B10-6'] / 20
        
        print("B검사 전처리 모두 완료")
        
        # 필요한 특성만 선택
        keep_columns = ['B3-yes-resp-mean', 'B3-resp-mean', 'B5-yes-resp-mean', 'B5-resp-mean', 
                       'B4-incon-yes-resp-mean', 'B4-con-yes-resp-mean', 'B1-color-yes-resp-mean', 
                       'B2-color-yes-resp-mean', 'B1-resp-mean', 'B2-resp-mean', 'B4-incon-no-resp-mean', 
                       'B5-no-resp-mean', 'B10-vis1-err-rate', 'B7-ans-rate', 'B2-subject1-ans-rate', 
                       'B4-con-no-resp-mean', 'B9-vis1-err-rate', 'B4-con-ans-rate', 'B10-no-seven-cr-rate', 
                       'B4-ans-rate', 'B10-seven-hit-rate', 'B1-subject1-ans-rate', 'B4-incon-ans-rate', 
                       'B10-vis2-resp-rate', 'B1-subject2-ans-rate', 'B5-ans-rate', 'B6-ans-rate']
        
        return post_df_B[keep_columns]

def main():
    # ---- 경로 변수 (필요에 따라 수정) ----
    TEST_DIR  = "./data"              # test.csv, A.csv, B.csv, sample_submission.csv 위치
    MODEL_DIR = "./model"             # lgbm_A.pkl, lgbm_B.pkl 위치
    OUT_DIR   = "./output"
    SAMPLE_SUB_PATH = os.path.join(TEST_DIR, "sample_submission.csv")
    OUT_PATH  = os.path.join(OUT_DIR, "submission.csv")

    # ---- 모델 로드 ----
    print("Load models...")
    model_A = joblib.load(os.path.join(MODEL_DIR, "A검사_logistic_model.pkl"))
    model_B = joblib.load(os.path.join(MODEL_DIR, "B검사_logistic_model.pkl"))
    print(" OK.")

    # ---- 테스트 데이터 로드 ----
    print("Load test data...")
    meta = pd.read_csv(os.path.join(TEST_DIR, "test.csv"))
    Araw = pd.read_csv(os.path.join(TEST_DIR, "./test/A.csv"))
    Braw = pd.read_csv(os.path.join(TEST_DIR, "./test/B.csv"))
    print(f" meta={len(meta)}, Araw={len(Araw)}, Braw={len(Braw)}")

    # ---- 매핑 ----
    A_df = meta.loc[meta["Test"] == "A", ["Test_id", "Test"]].merge(Araw, on="Test_id", how="left")
    B_df = meta.loc[meta["Test"] == "B", ["Test_id", "Test"]].merge(Braw, on="Test_id", how="left")
    print(f" mapped: A={len(A_df)}, B={len(B_df)}")

    # ---- 전처리 → 파생 (학습과 동일) ----
    A_feat = Preprocessor.A(A_df)
    B_feat = Preprocessor.B(B_df)
    
    # ---- 결측치를 0으로 채우기 ----
    print("Fill missing values with 0...")
    A_feat = A_feat.fillna(0)
    B_feat = B_feat.fillna(0)
    print(f" A검사 결측치 처리 완료: {A_feat.shape}")
    print(f" B검사 결측치 처리 완료: {B_feat.shape}")

    # ---- 예측 ----
    print("Inference Model...")
    predA = model_A.predict_proba(A_feat)[:,1] if len(A_feat) else np.array([])
    predB = model_B.predict_proba(B_feat)[:,1] if len(B_feat) else np.array([])

    # ---- Test_id와 합치기 ----
    subA = pd.DataFrame({"Test_id": A_df["Test_id"].values, "prob": predA})
    subB = pd.DataFrame({"Test_id": B_df["Test_id"].values, "prob": predB})
    probs = pd.concat([subA, subB], axis=0, ignore_index=True)

    # ---- sample_submission 기반 결과 생성 (Label 컬럼에 0~1 확률 채움) ----
    os.makedirs(OUT_DIR, exist_ok=True)
    sample = pd.read_csv(SAMPLE_SUB_PATH)
    # sample의 Test_id 순서에 맞추어 prob 병합
    out = sample.merge(probs, on="Test_id", how="left")
    out["Label"] = out["prob"].astype(float).fillna(0.0)
    out = out.drop(columns=["prob"])

    out.to_csv(OUT_PATH, index=False)
    print(f"✅ Saved: {OUT_PATH} (rows={len(out)})")

if __name__ == "__main__":
    main()
