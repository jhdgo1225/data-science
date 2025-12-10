"""
앙상블 모델 학습 (최적 하이퍼파라미터 사용)
- A검사 데이터셋 (data/A_filtered_90percent_filled.csv)
- B검사 데이터셋 (data/B_filtered_90percent_filled.csv)
"""

import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
import time
import json
import pickle

warnings.filterwarnings('ignore')

# ============================================================================
# 유틸리티 함수
# ============================================================================

def load_data(filepath):
    """데이터 로드"""
    print(f"\n{'='*80}")
    print(f"데이터 로드: {filepath}")
    print(f"{'='*80}")
    
    df = pd.read_csv(filepath)
    print(f"  - Shape: {df.shape}")
    print(f"  - 결측치: {df.isnull().sum().sum()}개")
    
    return df

def prepare_data(df, random_state=42):
	"""데이터 준비 (전체 데이터 사용)"""
	print(f"\n데이터 준비 중...")

	# Test_id와 Label 분리
	X = df.drop(['Test_id', 'Label'], axis=1)
	y = df['Label']

	print(f"  - 특성 개수: {X.shape[1]}")
	print(f"  - 샘플 개수: {X.shape[0]:,}")
	print(f"  - 클래스 분포:")
	print(f"    • 비위험군 (0): {(y == 0).sum():,}개 ({(y == 0).sum() / len(y) * 100:.2f}%)")
	print(f"    • 위험군 (1): {(y == 1).sum():,}개 ({(y == 1).sum() / len(y) * 100:.2f}%)")

	return X, y



# ============================================================================
# 모델 학습 (최적 하이퍼파라미터 사용)
# ============================================================================

def train_random_forest(X_train, y_train):
    """Random Forest 모델 학습"""
    print(f"\n{'='*80}")
    print("Random Forest 모델 학습")
    print(f"{'='*80}")
    
    # 최적 하이퍼파라미터
    params = {
        'n_estimators': 200,
        'max_depth': 20,
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'max_features': 'sqrt',
        'class_weight': 'balanced',
        'random_state': 42,
        'n_jobs': -1
    }
    
    print(f"  사용 파라미터: {params}")
    start_time = time.time()
    
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    
    elapsed_time = time.time() - start_time
    print(f"  ✓ 학습 완료 (소요 시간: {elapsed_time:.2f}초)")
    
    return model, params

def train_gradient_boosting(X_train, y_train):
    """Gradient Boosting 모델 학습"""
    print(f"\n{'='*80}")
    print("Gradient Boosting 모델 학습")
    print(f"{'='*80}")
    
    # 최적 하이퍼파라미터
    params = {
        'n_estimators': 200,
        'learning_rate': 0.05,
        'max_depth': 5,
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'subsample': 0.8,
        'random_state': 42
    }
    
    print(f"  사용 파라미터: {params}")
    start_time = time.time()
    
    model = GradientBoostingClassifier(**params)
    model.fit(X_train, y_train)
    
    elapsed_time = time.time() - start_time
    print(f"  ✓ 학습 완료 (소요 시간: {elapsed_time:.2f}초)")
    
    return model, params

def train_xgboost(X_train, y_train):
    """XGBoost 모델 학습"""
    print(f"\n{'='*80}")
    print("XGBoost 모델 학습")
    print(f"{'='*80}")
    
    # 클래스 불균형 계산
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    # 최적 하이퍼파라미터
    params = {
        'n_estimators': 200,
        'learning_rate': 0.05,
        'max_depth': 5,
        'min_child_weight': 1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'scale_pos_weight': scale_pos_weight,
        'random_state': 42,
        'use_label_encoder': False,
        'eval_metric': 'logloss'
    }
    
    print(f"  사용 파라미터: {params}")
    start_time = time.time()
    
    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    
    elapsed_time = time.time() - start_time
    print(f"  ✓ 학습 완료 (소요 시간: {elapsed_time:.2f}초)")
    
    return model, params

def train_lightgbm(X_train, y_train):
    """LightGBM 모델 학습"""
    print(f"\n{'='*80}")
    print("LightGBM 모델 학습")
    print(f"{'='*80}")
    
    # 최적 하이퍼파라미터
    params = {
        'n_estimators': 200,
        'learning_rate': 0.05,
        'max_depth': 5,
        'num_leaves': 31,
        'min_child_samples': 20,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'class_weight': 'balanced',
        'random_state': 42,
        'verbose': -1
    }
    
    print(f"  사용 파라미터: {params}")
    start_time = time.time()
    
    model = LGBMClassifier(**params)
    model.fit(X_train, y_train)
    
    elapsed_time = time.time() - start_time
    print(f"  ✓ 학습 완료 (소요 시간: {elapsed_time:.2f}초)")
    
    return model, params

def train_logistic_regression(X_train, y_train):
    """Logistic Regression 모델 학습"""
    print(f"\n{'='*80}")
    print("Logistic Regression 모델 학습")
    print(f"{'='*80}")
    
    # 최적 하이퍼파라미터
    params = {
        'C': 1.0,
        'penalty': 'l2',
        'solver': 'liblinear',
        'class_weight': 'balanced',
        'max_iter': 1000,
        'random_state': 42
    }
    
    print(f"  사용 파라미터: {params}")
    start_time = time.time()
    
    model = LogisticRegression(**params)
    model.fit(X_train, y_train)
    
    elapsed_time = time.time() - start_time
    print(f"  ✓ 학습 완료 (소요 시간: {elapsed_time:.2f}초)")
    
    return model, params

# ============================================================================
# 앙상블 모델
# ============================================================================
def create_voting_ensemble(models, X_train, y_train, voting='soft'):
    """Voting 앙상블 모델 생성 및 학습"""
    print(f"\n{'='*80}")
    print(f"Voting Ensemble 모델 생성 (voting={voting})")
    print(f"{'='*80}")
    
    # 모델 리스트 생성
    estimators = [(name, model) for name, model in models.items()]
    
    print(f"  사용 모델: {list(models.keys())}")
    
    # Voting Classifier 생성 및 학습
    voting_clf = VotingClassifier(estimators=estimators, voting=voting, n_jobs=-1)
    
    print("  모델 학습 중...")
    start_time = time.time()
    voting_clf.fit(X_train, y_train)
    elapsed_time = time.time() - start_time
    
    print(f"  ✓ 학습 완료 (소요 시간: {elapsed_time:.2f}초)")
    
    return voting_clf

# ============================================================================
# 메인 실행 함수
# ============================================================================

def run_pipeline(data_path, dataset_name):
    """전체 파이프라인 실행 (전체 데이터 학습)"""
    import os
    
    print(f"\n\n")
    print(f"{'#'*80}")
    print(f"# {dataset_name} 데이터셋 학습 (전체 데이터)")
    print(f"{'#'*80}")
    
    # 1. 데이터 로드
    df = load_data(data_path)
    
    # 2. 데이터 준비 (전체 데이터)
    X_train, y_train = prepare_data(df)
    
    # 3. 모델 학습 (최적 하이퍼파라미터 사용)
    best_models = {}
    best_params = {}
    
    # Random Forest
    print("\n" + "="*80)
    print("1/5 Random Forest")
    print("="*80)
    rf_model, rf_params = train_random_forest(X_train, y_train)
    best_models['Random Forest'] = rf_model
    best_params['Random Forest'] = rf_params
    
    # Gradient Boosting
    print("\n" + "="*80)
    print("2/5 Gradient Boosting")
    print("="*80)
    gb_model, gb_params = train_gradient_boosting(X_train, y_train)
    best_models['Gradient Boosting'] = gb_model
    best_params['Gradient Boosting'] = gb_params
    
    # XGBoost
    print("\n" + "="*80)
    print("3/5 XGBoost")
    print("="*80)
    xgb_model, xgb_params = train_xgboost(X_train, y_train)
    best_models['XGBoost'] = xgb_model
    best_params['XGBoost'] = xgb_params
    
    # LightGBM
    print("\n" + "="*80)
    print("4/5 LightGBM")
    print("="*80)
    lgbm_model, lgbm_params = train_lightgbm(X_train, y_train)
    best_models['LightGBM'] = lgbm_model
    best_params['LightGBM'] = lgbm_params
    
    # Logistic Regression
    print("\n" + "="*80)
    print("5/5 Logistic Regression")
    print("="*80)
    lr_model, lr_params = train_logistic_regression(X_train, y_train)
    best_models['Logistic Regression'] = lr_model
    best_params['Logistic Regression'] = lr_params
    
    # 4. Voting Ensemble (Soft Voting)
    print("\n" + "="*80)
    print("앙상블 모델 (Voting)")
    print("="*80)
    voting_model = create_voting_ensemble(best_models, X_train, y_train, voting='soft')
    best_models['Voting Ensemble (Soft)'] = voting_model
    
    # 5. model/ 디렉토리 생성
    os.makedirs('model', exist_ok=True)
    
    # 사용된 파라미터 저장
    params_file = f"model/{dataset_name.replace(' ', '_')}_model_params.json"
    with open(params_file, 'w', encoding='utf-8') as f:
        # numpy/float 타입을 일반 Python 타입으로 변환
        params_to_save = {}
        for model_name, params in best_params.items():
            params_to_save[model_name] = {}
            for k, v in params.items():
                if isinstance(v, (np.int64, np.float64)):
                    params_to_save[model_name][k] = str(v)
                elif isinstance(v, (int, float, str, bool)) or v is None:
                    params_to_save[model_name][k] = v
                else:
                    params_to_save[model_name][k] = str(v)
        json.dump(params_to_save, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ 모델 파라미터가 {params_file}에 저장되었습니다.")
    
    # 모델 객체 저장 (pickle) - 전체 딕셔너리
    models_file = f"model/{dataset_name.replace(' ', '_')}_trained_models.pkl"
    with open(models_file, 'wb') as f:
        pickle.dump(best_models, f)
    
    print(f"✓ 학습된 모델이 {models_file}에 저장되었습니다.")
    
    # Voting Ensemble 모델만 별도 저장 (추론용)
    voting_model_file = f"model/{dataset_name.replace(' ', '_')}_voting_model.pkl"
    with open(voting_model_file, 'wb') as f:
        pickle.dump(voting_model, f)
    
    print(f"✓ Voting Ensemble 모델이 {voting_model_file}에 저장되었습니다.")
    
    return best_models, best_params

# ============================================================================
# 실행
# ============================================================================

if __name__ == "__main__":
    print("\n" + "#"*80)
    print("# 앙상블 모델 학습 (최적 하이퍼파라미터 사용)")
    print("#"*80)
    
    # A검사 데이터셋
    a_models, a_params = run_pipeline(
        data_path='data/A_filtered_90percent_filled.csv',
        dataset_name='A검사'
    )
    
    # B검사 데이터셋
    b_models, b_params = run_pipeline(
        data_path='data/B_filtered_90percent_filled.csv',
        dataset_name='B검사'
    )
    
    print("\n\n" + "#"*80)
    print("# 전체 학습 완료!")
    print("#"*80)
    print("\n생성된 파일 (model/ 디렉토리):")
    print("\n[A검사 데이터셋]")
    print("  - model/A검사_model_params.json        (사용된 하이퍼파라미터)")
    print("  - model/A검사_trained_models.pkl       (전체 모델 객체)")
    print("  - model/A검사_voting_model.pkl         (Voting Ensemble 모델)")
    print("\n[B검사 데이터셋]")
    print("  - model/B검사_model_params.json        (사용된 하이퍼파라미터)")
    print("  - model/B검사_trained_models.pkl       (전체 모델 객체)")
    print("  - model/B검사_voting_model.pkl         (Voting Ensemble 모델)")
