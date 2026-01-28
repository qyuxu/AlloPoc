import os
import sys
import warnings

from sklearn.base import BaseEstimator, TransformerMixin
from torch import nn

warnings.filterwarnings('ignore')

import sys
model_name = "esm2+esm3+prott5+fpocket"
print(f"使用的模型名称: {model_name}")
MODEL_PATH = f"./{model_name}/AlloPED-pocket_3ensemble_{model_name}.pkl"
TEST_LIST_FILE = "./test_set.csv"  
FEATURE_DIR = f"./{model_name}" 
OUTPUT_DIR = f"/data_raid/zqxu/project/AlloPED/experiment/single_plm/{model_name}/test_results"

DEFAULT_TRANSFORMER_CONFIG = {
    "input_dim": 525,
    "d_model": 128,
    "nhead": 4,
    "num_layers": 2,
    "batch_size": 32
}

DEVICE = "cuda" if os.path.exists("/proc/driver/nvidia/version") else "cpu"
import pandas as pd
import numpy as np
import joblib
import torch
from sklearn.metrics import (
    precision_score, recall_score, confusion_matrix, matthews_corrcoef,
    roc_auc_score, accuracy_score, average_precision_score, f1_score
)
from sklearn.exceptions import UndefinedMetricWarning


class FeatureDataset(torch.utils.data.Dataset):

    def __init__(self, X, y=None):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y) if y is not None else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


class GlobalContextTransformer(nn.Module):

    def __init__(self, input_dim=525, d_model=512, nhead=8, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model

        self.feature_proj = nn.Linear(input_dim, d_model)

        self.pos_encoding = nn.Parameter(torch.randn(1, 10000, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.global_context_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),  # 0层：global_context_fusion.0
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, input_dim)  # 3层：global_context_fusion.3
        )

        self.cls_head = nn.Linear(d_model, 2)

    def forward(self, x):
        batch_size = x.shape[0]

        x_proj = self.feature_proj(x)  # 对应feature_proj.weight/bias

        x_proj_seq = x_proj.unsqueeze(1)
        x_proj_seq = x_proj_seq + self.pos_encoding[:, :1, :]

        x_global_seq = self.transformer_encoder(x_proj_seq)
        x_global = x_global_seq.squeeze(1)  # [B, 512]

        x_fused = torch.cat([x_global, x_proj], dim=1)
        x_enhanced = self.global_context_fusion(x_fused)  # 对应global_context_fusion.*

        cls_logits = self.cls_head(x_global)  # 对应cls_head.weight/bias

        return x_enhanced, cls_logits


class GlobalContextFeatureFuser(BaseEstimator, TransformerMixin):

    def __init__(self, input_dim=525, d_model=512, nhead=8, num_layers=2,
                 lr=1e-3, epochs=30, batch_size=64, dropout=0.1, random_state=42):
        self.input_dim = input_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout = dropout
        self.random_state = random_state
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if self.model is None:
            raise ValueError("Transformer模型未初始化！")

        self.model.eval()
        dataset = FeatureDataset(X)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=False, num_workers=0
        )

        fused_features = []
        with torch.no_grad():
            for batch_X in dataloader:
                batch_X = batch_X.to(self.device)
                x_enhanced, _ = self.model(batch_X)  # 取增强特征（525维）
                fused_features.append(x_enhanced.cpu().numpy())

        X_enhanced = np.concatenate(fused_features, axis=0)
        X_combined = np.hstack([X, X_enhanced])  # 525 + 525 = 1050维

        return X_combined



def check_paths():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"❌ 模型文件不存在: {MODEL_PATH}")
    if not os.path.exists(TEST_LIST_FILE):
        raise FileNotFoundError(f"❌ 测试集列表文件不存在: {TEST_LIST_FILE}")
    if not os.path.exists(FEATURE_DIR):
        raise FileNotFoundError(f"❌ 特征目录不存在: {FEATURE_DIR}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"✅ 路径检查通过，输出目录: {OUTPUT_DIR}")


def load_trained_model(model_path):
    print(f"\n📥 加载模型: {os.path.basename(model_path)}")
    try:
        model_data = joblib.load(model_path)
        model_info = {
            "ensemble_models": model_data["ensemble_models"],
            "scaler": model_data.get("scaler"),
            "ensemble_scalers": model_data.get("ensemble_scalers"),
            "feature_names": model_data["feature_names"],
            "feature_mask": model_data["feature_mask"],
            "mean_threshold": model_data.get("mean_threshold"),
            "optimal_thresholds": model_data.get("optimal_thresholds"),
            "model_type": model_data.get("model_type", "集成模型"),
            "n_ensembles": model_data.get("n_ensembles", len(model_data["ensemble_models"]))
        }

        fuser = None
        if "feature_fuser" in model_data and model_data["feature_fuser"] is not None:
            try:
                fuser = model_data["feature_fuser"]
                fuser.model = fuser.model.to(fuser.device)
                fuser.model.eval()
                print(f"✅ Transformer融合器加载成功！配置：")
                print(f"   - input_dim: {fuser.input_dim}, d_model: {fuser.d_model}")
                print(f"   - nhead: {fuser.nhead}, num_layers: {fuser.num_layers}")
                model_info["fuser"] = fuser
            except Exception as e:
                print(f"⚠️ Transformer加载失败（详细错误）: {str(e)}")
                import traceback
                traceback.print_exc()

        model_info["selected_features"] = np.array(model_info["feature_names"])[model_info["feature_mask"]].tolist()
        print(
            f"✅ 模型加载成功 (集成模型数: {model_info['n_ensembles']}, 特征数: {len(model_info['selected_features'])})")
        return model_info

    except Exception as e:
        raise RuntimeError(f"❌ 模型加载失败: {str(e)}")


def load_test_data(feature_dir, test_list_file, feature_names):
    print(f"\n📥 加载测试数据...")
    test_list = pd.read_csv(test_list_file)
    if "PDBID" not in test_list.columns:
        raise ValueError(f"❌ 测试集列表文件必须包含'PDBID'列")
    test_pdbids = test_list["PDBID"].tolist()

    all_test_data = []
    feature_suffix = "_combined_structure_features.csv"
    for filename in os.listdir(feature_dir):
        if filename.endswith(feature_suffix):
            pdbid = filename.replace(feature_suffix, "")
            if pdbid in test_pdbids:
                file_path = os.path.join(feature_dir, filename)
                df = pd.read_csv(file_path)

                required_cols = ["pocket_name", "label"] + feature_names
                missing_cols = [col for col in required_cols if col not in df.columns]
                if missing_cols:
                    print(f"⚠️ 特征文件 {filename} 缺失列: {missing_cols}，跳过")
                    continue

                df = df[required_cols]
                all_test_data.append(df)
                print(f"✅ 加载: {filename} (样本数: {len(df)})")

    if not all_test_data:
        raise ValueError(f"❌ 未找到任何有效的测试特征文件")

    test_data = pd.concat(all_test_data, ignore_index=True)
    print(f"✅ 测试数据加载完成 (总样本数: {len(test_data)}, 阳性样本: {test_data['label'].sum()})")
    return test_data


def preprocess_features(X_test, model_info):
    print(f"\n🔧 特征预处理 (原始维度: {X_test.shape})")

    X_processed = X_test.copy()
    if model_info["scaler"] is not None:
        X_processed = model_info["scaler"].transform(X_processed)
        print(f"✅ 全局标准化完成")
    elif model_info["ensemble_scalers"]:
        X_processed = model_info["ensemble_scalers"][0].transform(X_processed)
        print(f"✅ 单个模型标准化完成")

    X_selected = X_processed[:, model_info["feature_mask"]]
    print(f"✅ 特征筛选完成 (筛选后维度: {X_selected.shape})")

    X_combined = X_selected  # 默认用原始特征
    if model_info.get("fuser") is not None:
        try:
            X_combined = model_info["fuser"].transform(X_selected)  # 拼接后1050维
            print(f"✅ Transformer融合完成 (融合后维度: {X_combined.shape})")
        except Exception as e:
            print(f"⚠️ Transformer融合失败（使用原始特征）: {str(e)}")
            import traceback
            traceback.print_exc()

    return X_combined

def predict_and_evaluate(X_processed, y_test, model_info):
    print(f"\n📊 模型预测与评估...")

    all_probas = []
    for i, model in enumerate(model_info["ensemble_models"]):
        proba = model.predict_proba(X_processed)[:, 1]
        all_probas.append(proba)
        print(f"✅ 集成模型 {i + 1}/{model_info['n_ensembles']} 预测完成")

    y_proba = np.mean(all_probas, axis=0)

    if model_info["mean_threshold"] is not None:
        threshold = model_info["mean_threshold"]
    elif model_info["optimal_thresholds"] is not None:
        threshold = np.mean(model_info["optimal_thresholds"]) if isinstance(model_info["optimal_thresholds"],
                                                                            (list, np.ndarray)) else model_info[
            "optimal_thresholds"]
    else:
        threshold = 0.5
    threshold=0.45
    print(f"✅ 使用分类阈值: {threshold:.3f}")

    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    metrics = {
        "准确率(Accuracy)": accuracy_score(y_test, y_pred),
        "精确率(Precision)": precision_score(y_test, y_pred, zero_division=0),
        "召回率(Recall)": recall_score(y_test, y_pred, zero_division=0),
        "特异性(Specificity)": tn / (tn + fp) if (tn + fp) != 0 else 0,
        "MCC": matthews_corrcoef(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0,
        "AUPR": average_precision_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0,
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "使用阈值": threshold,
        "Transformer融合": model_info.get("fuser") is not None
    }

    print("\n" + "=" * 60)
    print("📈 模型性能评估结果")
    print("=" * 60)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k:<20}: {v:.3f}")
        else:
            print(f"{k:<20}: {v}")
    print("=" * 60)

    return y_pred, y_proba, metrics


def save_results(test_data, y_pred, y_proba, metrics, model_info):
    result_df = test_data[["pocket_name", "label"]].copy()
    result_df.columns = ["pocket_name", "true_label"]
    result_df["predicted_label"] = y_pred
    result_df["probability"] = y_proba
    result_df["used_threshold"] = metrics["使用阈值"]
    result_df["marking"] = result_df.apply(
        lambda row: "correct" if row["true_label"] == row["predicted_label"] == 1
        else "false" if row["true_label"] != row["predicted_label"]
        else "", axis=1
    )
    csv_path = os.path.join(OUTPUT_DIR, "test_predictions.csv")
    result_df.to_csv(csv_path, index=False)
    print(f"\n💾 预测详情已保存: {csv_path}")

    report_path = os.path.join(OUTPUT_DIR, "test_metrics.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("口袋预测模型测试报告\n")
        f.write("=" * 60 + "\n")
        f.write(f"模型名称: {os.path.basename(MODEL_PATH)}\n")
        f.write(f"集成模型数: {model_info['n_ensembles']}\n")
        f.write(f"特征数: {len(model_info['selected_features'])}\n")
        f.write(f"Transformer融合: {metrics['Transformer融合']}\n")
        f.write(f"测试样本数: {len(result_df)}\n")
        f.write(f"阳性样本数: {result_df['true_label'].sum()}\n")
        f.write("\n性能指标:\n")
        for k, v in metrics.items():
            if isinstance(v, float):
                f.write(f"{k:<20}: {v:.3f}\n")
            else:
                f.write(f"{k:<20}: {v}\n")
    print(f"💾 评估报告已保存: {report_path}")

    error_samples = result_df[result_df["marking"] == "false"]
    if len(error_samples) > 0:
        error_path = os.path.join(OUTPUT_DIR, "error_analysis.csv")
        error_samples.to_csv(error_path, index=False)
        print(f"💾 错误分析已保存: {error_path} (误分类样本数: {len(error_samples)})")


def main():
    try:
        check_paths()

        model_info = load_trained_model(MODEL_PATH)

        test_data = load_test_data(FEATURE_DIR, TEST_LIST_FILE, model_info["feature_names"])
        X_test = test_data[model_info["feature_names"]].values
        y_test = test_data["label"].values.astype(int)

        X_processed = preprocess_features(X_test, model_info)

        y_pred, y_proba, metrics = predict_and_evaluate(X_processed, y_test, model_info)

        save_results(test_data, y_pred, y_proba, metrics, model_info)

        print("\n🎉 测试流程全部完成！结果已保存至: {}".format(OUTPUT_DIR))

    except Exception as e:
        print(f"\n❌ 测试流程失败: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

