import os
os.environ['SCIPY_ARRAY_API'] = '1'
os.environ['SKLEARN_ARRAY_API'] = '1'

import numpy as np
import pandas as pd
import joblib
import logging
import sys
from sklearn.metrics import (
    precision_score, recall_score, confusion_matrix,
    matthews_corrcoef, roc_auc_score, auc, accuracy_score, f1_score, precision_recall_curve
)
import warnings
warnings.filterwarnings('ignore')

MODEL_PATH = "./model.pkl"
TEST_LIST_FILE = "./test_set.csv"
FEATURE_DIR = "./data/features"
OUTPUT_DIR = "./output/test"

os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(OUTPUT_DIR, "test_log.txt"))
    ]
)

def load_test_data(feature_dir, test_list_path):
    logging.info(f"读取测试集列表: {test_list_path}")
    test_list_df = pd.read_csv(test_list_path)
    test_pdbids = set(test_list_df['PDBID'].astype(str).tolist())

    all_data = []
    pocket_to_pdbid = {}

    logging.info(f"正在从特征目录提取测试集样本...")
    for file in os.listdir(feature_dir):
        if file.endswith('_combined_features.csv'):
            pdbid = file.replace("_combined_features.csv", "")

            if pdbid in test_pdbids:
                df = pd.read_csv(os.path.join(feature_dir, file))
                for pocket_name in df['pocket_name']:
                    pocket_to_pdbid[pocket_name] = pdbid
                all_data.append(df)

    if not all_data:
        raise ValueError("在特征目录中没有找到任何属于测试集的特征文件，请检查 PDBID 匹配逻辑！")

    df_test = pd.concat(all_data, ignore_index=True)
    logging.info(f"成功加载测试集: 包含 {len(all_data)} 个 PDB, 共 {len(df_test)} 个 Pocket 样本。")
    return df_test

def evaluate_predictions(y_true, y_pred_prob, threshold):
    y_pred = (y_pred_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    precision_curve_out, recall_curve_out, _ = precision_recall_curve(y_true, y_pred_prob)

    auc_val = roc_auc_score(y_true, y_pred_prob)
    aupr_val = auc(recall_curve_out, precision_curve_out)
    mcc_val = matthews_corrcoef(y_true, y_pred)
    acc_val = accuracy_score(y_true, y_pred)
    f1_val = f1_score(y_true, y_pred, zero_division=0)
    pre_val = precision_score(y_true, y_pred, zero_division=0)
    rec_val = recall_score(y_true, y_pred, zero_division=0)
    spe_val = tn / (tn + fp) if (tn + fp) else 0

    return {
        'Acc': acc_val, 'Pre': pre_val, 'Recall': rec_val, 'Spe': spe_val,
        'MCC': mcc_val, 'AUC': auc_val, 'AUPR': aupr_val, 'F1': f1_val,
        'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn)
    }

def main():
    logging.info(f"正在加载模型文件: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"找不到模型文件: {MODEL_PATH}")

    model_data = joblib.load(MODEL_PATH)

    models = model_data['ensemble_models']
    scalers = model_data['ensemble_scalers']
    feature_mask = model_data['feature_mask']
    mean_threshold = model_data['mean_threshold']

    logging.info(f"模型加载成功！")
    logging.info(f"  - 模型类型: {model_data.get('model_type', 'Unknown')}")
    logging.info(f"  - 集成模型数量: {len(models)}")
    logging.info(f"  - 保留特征数: {sum(feature_mask)}")
    logging.info(f"  - 推理判定阈值: {mean_threshold:.4f} (Method: {model_data.get('threshold_method', 'Unknown')})")

    df_test = load_test_data(FEATURE_DIR, TEST_LIST_FILE)

    pocket_names = df_test['pocket_name'].values
    y_test = df_test['label'].values.astype(int)
    X_test_full = df_test.drop(['pocket_name', 'label'], axis=1).values

    X_test = X_test_full[:, feature_mask]

    logging.info(f"开始使用 {len(models)} 个集成模型进行预测并求概率平均...")
    all_preds = []
    for idx, (model, scaler) in enumerate(zip(models, scalers)):
        X_test_scaled = scaler.transform(X_test)
        prob = model.predict_proba(X_test_scaled)[:, 1]
        all_preds.append(prob)
        logging.info(f"  -> 完成子模型 {idx+1}/{len(models)} 的预测。")

    final_prob = np.mean(all_preds, axis=0)

    logging.info("计算评估指标...")
    metrics = evaluate_predictions(y_test, final_prob, threshold=mean_threshold)

    logging.info("\n" + "="*50)
    logging.info(f"{'TEST SET PERFORMANCE':^50}")
    logging.info("="*50)
    logging.info(f"  Accuracy    : {metrics['Acc']:.4f}")
    logging.info(f"  Precision   : {metrics['Pre']:.4f}")
    logging.info(f"  Recall      : {metrics['Recall']:.4f}")
    logging.info(f"  Specificity : {metrics['Spe']:.4f}")
    logging.info(f"  MCC         : {metrics['MCC']:.4f}")
    logging.info(f"  AUC         : {metrics['AUC']:.4f}")
    logging.info(f"  AUPR        : {metrics['AUPR']:.4f}")
    logging.info(f"  F1 Score    : {metrics['F1']:.4f}")
    logging.info("-"*50)
    logging.info(f"  Confusion Matrix -> TP: {metrics['TP']}, FP: {metrics['FP']}, TN: {metrics['TN']}, FN: {metrics['FN']}")
    logging.info("="*50 + "\n")

    results_df = pd.DataFrame({
        'pocket_name': pocket_names,
        'True_Label': y_test,
        'Probability': final_prob,
        'Predict_Label': (final_prob >= mean_threshold).astype(int)
    })
    pred_csv_path = os.path.join(OUTPUT_DIR, "test_predictions.csv")
    results_df.to_csv(pred_csv_path, index=False)
    logging.info(f"详细预测结果已保存至: {pred_csv_path}")

    txt_output_path = os.path.join(OUTPUT_DIR, "test_metrics.txt")
    target_columns = ['Acc', 'Pre', 'Recall', 'Spe', 'MCC', 'AUC', 'AUPR', 'F1']

    with open(txt_output_path, 'w') as f:
        f.write("Test Set Evaluation Results\n")
        f.write(f"Model Path: {MODEL_PATH}\n")
        f.write(f"Test Set Size: {len(y_test)} pockets\n")
        f.write(f"Used Threshold: {mean_threshold:.4f}\n\n")

        f.write("\t".join(target_columns) + "\n")
        formatted_values = [f"{metrics[col]:.4f}" for col in target_columns]
        f.write("\t".join(formatted_values) + "\n")

    logging.info(f"测试集性能指标(TXT格式)已保存至: {txt_output_path}")
    logging.info("测试运行完毕！")

if __name__ == "__main__":
    main()
