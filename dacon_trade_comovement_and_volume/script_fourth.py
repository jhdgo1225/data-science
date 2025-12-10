import pandas as pd
import numpy as np
from tqdm import tqdm
import math

# 다양한 회귀 모델 import
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# 모델 평가 및 선택을 위한 import
from sklearn.model_selection import cross_val_score, train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

train = pd.read_csv('/scratch/e1430a14/workspace/trade_comovement/train.csv')
train.info()

# year, month, item_id 기준으로 value 합산 (seq만 다르다면 value 합산)
monthly = (
    train
    .groupby(["item_id", "year", "month"], as_index=False)["value"]
    .sum()
)

# year, month를 하나의 키(ym)로 묶기
monthly["ym"] = pd.to_datetime(
    monthly["year"].astype(str) + "-" + monthly["month"].astype(str).str.zfill(2)
)

# item_id × ym 피벗 (월별 총 무역량 매트릭스 생성)
pivot = (
    monthly
    .pivot(index="item_id", columns="ym", values="value")
    .fillna(0.0)
)

pivot.head()

def safe_corr(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])

def find_comovement_pairs(pivot, max_lag=6, min_nonzero=12, corr_threshold=0.4):
    items = pivot.index.to_list()
    months = pivot.columns.to_list()
    n_months = len(months)

    results = []

    for i, leader in tqdm(enumerate(items)):
        x = pivot.loc[leader].values.astype(float)
        if np.count_nonzero(x) < min_nonzero:
            continue

        for follower in items:
            if follower == leader:
                continue

            y = pivot.loc[follower].values.astype(float)
            if np.count_nonzero(y) < min_nonzero:
                continue

            best_lag = None
            best_corr = 0.0

            # lag = 1 ~ max_lag 탐색
            for lag in range(1, max_lag + 1):
                if n_months <= lag:
                    continue
                corr = safe_corr(x[:-lag], y[lag:])
                if abs(corr) > abs(best_corr):
                    best_corr = corr
                    best_lag = lag

            # 임계값 이상이면 공행성쌍으로 채택
            if best_lag is not None and abs(best_corr) >= corr_threshold:
                results.append({
                    "leading_item_id": leader,
                    "following_item_id": follower,
                    "best_lag": best_lag,
                    "max_corr": best_corr,
                })

    pairs = pd.DataFrame(results)
    return pairs

pairs = find_comovement_pairs(pivot)
print("탐색된 공행성쌍 수:", len(pairs))
pairs.head()
best_lag_max = pairs['best_lag'].max()

def build_training_data(pivot, pairs):
	"""
	공행성쌍 + 시계열을 이용해 (X, y) 학습 데이터를 만드는 함수
	input X:
		- b_t, b_t_1, a_t_lag, max_corr, best_lag
	target y:
		- b_t_plus_1
	"""
	months = pivot.columns.to_list()
	n_months = len(months)

	rows = []

	for row in pairs.itertuples(index=False):
		leader = row.leading_item_id
		follower = row.following_item_id
		lag = int(row.best_lag)
		corr = float(row.max_corr)

		if leader not in pivot.index or follower not in pivot.index:
			continue

		a_series = pivot.loc[leader].values.astype(float)
		b_series = pivot.loc[follower].values.astype(float)

		# t+1이 존재하고, t-lag >= 0인 구간만 학습에 사용
		for t in range(max(lag, 1) + best_lag_max, n_months - 1):
			b_t = b_series[t]
			a_t_lag = a_series[t - lag]
			a_t_lag_plus_1 = a_series[t - lag + 1]
			b_t_plus_1 = b_series[t + 1]

			row = {}
			row["a_t_lag"] = a_t_lag
			row["a_t_lag_plus_1"] = a_t_lag_plus_1
			for i in range(best_lag_max):
				row[f'a_t_lag_{i+1}'] = a_series[t-lag-(i+1)]
			row["b_t"] = b_t
			for i in range(best_lag_max):
				row[f'b_t_{i+1}'] = b_series[t-(i+1)]
			row["max_corr"] = corr
			row["best_lag"] = float(lag)
			row["target"] = b_t_plus_1
			rows.append(row)

	df_train = pd.DataFrame(rows)
	return df_train

df_train_model = build_training_data(pivot, pairs)
print('생성된 학습 데이터의 shape :', df_train_model.shape)
df_train_model.head()

# 회귀모델 학습 및 앙상블
feature_cols = ['a_t_lag', 'a_t_lag_plus_1']
for i in range(best_lag_max):
	feature_cols.append(f'a_t_lag_{i+1}')
feature_cols.append('b_t')
for i in range(best_lag_max):
	feature_cols.append(f'b_t_{i+1}')
feature_cols.append('max_corr')
feature_cols.append('best_lag')

train_X = df_train_model[feature_cols].values
train_y = df_train_model["target"].values

# 학습/검증 데이터 분할
X_train, X_val, y_train, y_val = train_test_split(
    train_X, train_y, test_size=0.2, random_state=42
)

# 다양한 회귀 모델 정의
models = {
    'LinearRegression': LinearRegression(),
    'Ridge': Ridge(),
    'Lasso': Lasso(),
    'ElasticNet': ElasticNet(),
    'DecisionTree': DecisionTreeRegressor(random_state=42),
    'RandomForest': RandomForestRegressor(random_state=42, n_jobs=-1),
    'GradientBoosting': GradientBoostingRegressor(random_state=42),
    'XGBoost': XGBRegressor(random_state=42, n_jobs=-1),
    'LightGBM': LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1),
    'KNN': KNeighborsRegressor()
}

# 하이퍼파라미터 그리드 정의 (확장된 버전)
param_grids = {
    'LinearRegression': {},
    'Ridge': {
        'alpha': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0],
        'solver': ['auto', 'svd', 'cholesky', 'lsqr']
    },
    'Lasso': {
        'alpha': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0],
        'max_iter': [1000, 5000, 10000]
    },
    'ElasticNet': {
        'alpha': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
        'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9],
        'max_iter': [1000, 5000, 10000]
    },
    'DecisionTree': {
        'max_depth': [3, 5, 7, 10, 15, 20, None],
        'min_samples_split': [2, 5, 10, 20],
        'min_samples_leaf': [1, 2, 4, 8],
        'max_features': ['sqrt', 'log2', None]
    },
    'RandomForest': {
        'n_estimators': [50, 100, 200, 300, 500],
        'max_depth': [5, 10, 15, 20, 30, None],
        'min_samples_split': [2, 5, 10, 20],
        'min_samples_leaf': [1, 2, 4, 8],
        'max_features': ['sqrt', 'log2', None]
    },
    'GradientBoosting': {
        'n_estimators': [50, 100, 200, 300, 500],
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.001, 0.01, 0.05, 0.1, 0.2, 0.3],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'subsample': [0.6, 0.8, 1.0]
    },
    'XGBoost': {
        'n_estimators': [50, 100, 200, 300, 500],
        'max_depth': [3, 5, 7, 9, 11],
        'learning_rate': [0.001, 0.01, 0.05, 0.1, 0.2, 0.3],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'gamma': [0, 0.1, 0.5, 1],
        'reg_alpha': [0, 0.1, 1, 10],
        'reg_lambda': [0.1, 1, 10]
    },
    'LightGBM': {
        'n_estimators': [50, 100, 200, 300, 500],
        'max_depth': [3, 5, 7, 9, 11],
        'learning_rate': [0.001, 0.01, 0.05, 0.1, 0.2, 0.3],
        'num_leaves': [15, 31, 63, 127],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'reg_alpha': [0, 0.1, 1, 10],
        'reg_lambda': [0, 0.1, 1, 10],
        'min_child_samples': [5, 10, 20, 30]
    },
    'KNN': {
        'n_neighbors': [3, 5, 7, 9, 11, 15, 20],
        'weights': ['uniform', 'distance'],
        'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute'],
        'p': [1, 2]
    }
}

# 각 모델 학습 및 평가 (하이퍼파라미터 튜닝 포함)
results = []
trained_models = {}

print("=" * 80)
print("하이퍼파라미터 튜닝 및 모델 성능 평가")
print("=" * 80)

for name, model in models.items():
    print(f"\n{name} 튜닝 중...")
    
    # 하이퍼파라미터 튜닝
    if param_grids[name]:  # 파라미터가 있는 경우만 GridSearch 수행
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grids[name],
            cv=3,
            scoring='neg_mean_squared_error',
            n_jobs=-1,
            verbose=0
        )
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        print(f"  최적 파라미터: {grid_search.best_params_}")
    else:
        best_model = model
        best_model.fit(X_train, y_train)
    
    trained_models[name] = best_model
    
    # 예측
    y_pred = best_model.predict(X_val)
    
    # 평가
    mse = mean_squared_error(y_val, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_val, y_pred)
    r2 = r2_score(y_val, y_pred)
    
    results.append({
        'Model': name,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    })
    
    print(f"  {name:20s} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")

# 결과를 DataFrame으로 정리
results_df = pd.DataFrame(results).sort_values('RMSE')
print("\n" + "=" * 80)
print("모델 성능 순위 (RMSE 기준)")
print("=" * 80)
print(results_df.to_string(index=False))

# 상위 3개 모델 선택
top_models = results_df.head(3)['Model'].tolist()
print("\n" + "=" * 80)
print(f"앙상블에 사용할 상위 3개 모델: {', '.join(top_models)}")
print("=" * 80)

# VotingRegressor를 이용한 앙상블
ensemble_estimators = [(name, trained_models[name]) for name in top_models]
voting_reg = VotingRegressor(estimators=ensemble_estimators)
voting_reg.fit(X_train, y_train)

# 앙상블 모델 평가
y_pred_ensemble = voting_reg.predict(X_val)
rmse_ensemble = np.sqrt(mean_squared_error(y_val, y_pred_ensemble))
mae_ensemble = mean_absolute_error(y_val, y_pred_ensemble)
r2_ensemble = r2_score(y_val, y_pred_ensemble)

print("\n" + "=" * 80)
print("앙상블 모델 성능")
print("=" * 80)
print(f"RMSE: {rmse_ensemble:.4f}")
print(f"MAE: {mae_ensemble:.4f}")
print(f"R2: {r2_ensemble:.4f}")

# 최종 모델 선택 (앙상블 vs 최고 성능 개별 모델)
best_individual_model = results_df.iloc[0]['Model']
best_individual_rmse = results_df.iloc[0]['RMSE']

if rmse_ensemble < best_individual_rmse:
    print(f"\n✓ 최종 선택: 앙상블 모델 (RMSE: {rmse_ensemble:.4f})")
    reg = voting_reg
    final_model_name = "Ensemble"
else:
    print(f"\n✓ 최종 선택: {best_individual_model} (RMSE: {best_individual_rmse:.4f})")
    reg = trained_models[best_individual_model]
    final_model_name = best_individual_model

# 최종 모델을 전체 데이터로 재학습
reg.fit(train_X, train_y)
print(f"\n최종 모델({final_model_name})을 전체 학습 데이터로 재학습 완료!")

def predict(pivot, pairs, reg):
	months = pivot.columns.to_list()
	n_months = len(months)

	# 가장 마지막 두 달 index (2025-7, 2025-6)
	t_last = n_months - 1
	t_prev = n_months - 2

	preds = []

	for row in tqdm(pairs.itertuples(index=False)):
		leader = row.leading_item_id
		follower = row.following_item_id
		lag = int(row.best_lag)
		corr = float(row.max_corr)

		if leader not in pivot.index or follower not in pivot.index:
			continue

		a_series = pivot.loc[leader].values.astype(float)
		b_series = pivot.loc[follower].values.astype(float)

		# t_last - lag 가 0 이상인 경우만 예측
		if t_last - lag < 0:
			continue

		b_t = b_series[t_last]
		a_t_lag = a_series[t_last - lag]
		a_t_lag_plus_1 = a_series[t_last - lag + 1]

		features = [a_t_lag, a_t_lag_plus_1]
		for i in range(best_lag_max):
			features.append(a_series[t_last - lag - (i + 1)])
		features.append(b_t)
		for i in range(best_lag_max):
			features.append(b_series[t_last - (i + 1)])
		features.append(corr)
		features.append(float(lag))
		X_test = np.array([features])
		y_pred = reg.predict(X_test)[0]

		# (후처리 1) 음수 예측 → 0으로 변환
		# (후처리 2) 소수점 → 정수 변환 (무역량은 정수 단위)
		y_pred = max(0.0, float(y_pred))
		y_pred = int(round(y_pred))

		preds.append({
			"leading_item_id": leader,
			"following_item_id": follower,
			"value": y_pred,
		})

	df_pred = pd.DataFrame(preds)
	return df_pred

submission = predict(pivot, pairs, reg)
submission.head()
submission.to_csv('/scratch/e1430a14/workspace/trade_comovement/submit3.csv', index=False)