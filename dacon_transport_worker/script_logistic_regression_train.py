"""
로지스틱 회귀 모델 학습 (최적 하이퍼파라미터)
- A검사 데이터셋 (data/A_filtered_90percent_filled.csv)
- B검사 데이터셋 (data/B_filtered_90percent_filled.csv)
"""

import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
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
# 로지스틱 회귀 모델 학습
# ============================================================================

def train_logistic_regression(X_train, y_train, dataset_name='A검사'):
    """로지스틱 회귀 모델 학습"""
    print(f"\n{'='*80}")
    print(f"로지스틱 회귀 모델 학습 ({dataset_name})")
    print(f"{'='*80}")
    
    # A검사와 B검사 모두 동일한 파라미터 사용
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
# 메인 실행 함수
# ============================================================================

def run_logistic_pipeline(data_path, dataset_name):
    """로지스틱 회귀 파이프라인 실행 (전체 데이터 학습)"""
    import os
    
    print(f"\n\n")
    print(f"{'#'*80}")
    print(f"# {dataset_name} 데이터셋 - 로지스틱 회귀 모델 학습 (전체 데이터)")
    print(f"{'#'*80}")
    
    # 1. 데이터 로드
    df = load_data(data_path)
    
    # 2. 데이터 준비 (전체 데이터)
    X_train, y_train = prepare_data(df)
    
    # 3. 로지스틱 회귀 모델 학습
    models = {}
    params_dict = {}
    
    print("\n" + "="*80)
    print(f"{dataset_name} - 로지스틱 회귀 모델")
    print("="*80)
    lr_model, lr_params = train_logistic_regression(X_train, y_train, dataset_name)
    models['Logistic Regression'] = lr_model
    params_dict['Logistic Regression'] = lr_params
    
    # 4. model/ 디렉토리 생성
    os.makedirs('model', exist_ok=True)
    
    # 5. 결과 파일 저장
    # 사용된 파라미터 저장
    params_file = f"model/{dataset_name.replace(' ', '_')}_logistic_params.json"
    with open(params_file, 'w', encoding='utf-8') as f:
        params_to_save = {}
        for model_name, params in params_dict.items():
            params_to_save[model_name] = {}
            for k, v in params.items():
                if isinstance(v, (np.int64, np.float64)):
                    params_to_save[model_name][k] = str(v)
                elif isinstance(v, (int, float, str, bool)) or v is None:
                    params_to_save[model_name][k] = v
                else:
                    params_to_save[model_name][k] = str(v)
        json.dump(params_to_save, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ 로지스틱 회귀 모델 파라미터가 {params_file}에 저장되었습니다.")
    
    # 모델 객체 저장
    models_file = f"model/{dataset_name.replace(' ', '_')}_logistic_model.pkl"
    with open(models_file, 'wb') as f:
        pickle.dump(lr_model, f)
    
    print(f"✓ 학습된 로지스틱 회귀 모델이 {models_file}에 저장되었습니다.")
    
    return models, params_dict

# ============================================================================
# 실행
# ============================================================================

if __name__ == "__main__":
    print("\n" + "#"*80)
    print("# 로지스틱 회귀 모델 학습 (최적 하이퍼파라미터)")
    print("#"*80)
    
    # A검사 데이터셋
    a_models, a_params = run_logistic_pipeline(
        data_path='data/A_filtered_90percent_filled.csv',
        dataset_name='A검사'
    )
    
    # B검사 데이터셋
    b_models, b_params = run_logistic_pipeline(
        data_path='data/B_filtered_90percent_filled.csv',
        dataset_name='B검사'
    )
    
    print("\n\n" + "#"*80)
    print("# 전체 학습 완료!")
    print("#"*80)
    print("\n생성된 파일 (model/ 디렉토리):")
    print("\n[A검사 데이터셋]")
    print("  - model/A검사_logistic_params.json     (로지스틱 회귀 모델 파라미터)")
    print("  - model/A검사_logistic_model.pkl       (학습된 로지스틱 회귀 모델)")
    print("\n[B검사 데이터셋]")
    print("  - model/B검사_logistic_params.json     (로지스틱 회귀 모델 파라미터)")
    print("  - model/B검사_logistic_model.pkl       (학습된 로지스틱 회귀 모델)")
    
    print("\n" + "="*80)
    print("로지스틱 회귀 모델 특징:")
    print("="*80)
    print("  • 빠른 학습 속도")
    print("  • 해석 가능한 결과 (계수를 통한 특성 중요도 파악)")
    print("  • 클래스 불균형 처리 (class_weight='balanced')")
    print("  • L2 정규화로 과적합 방지")
