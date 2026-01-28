import os
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from lightgbm import LGBMClassifier
from sklearn.base import clone, BaseEstimator, TransformerMixin
from sklearn.ensemble import VotingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    precision_score, recall_score, confusion_matrix,
    matthews_corrcoef, roc_auc_score, roc_curve, precision_recall_curve, auc, accuracy_score
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier, RUSBoostClassifier, \
    BalancedBaggingClassifier
from catboost import CatBoostClassifier
import joblib
from xgboost import XGBClassifier
import json
from collections import defaultdict
import pickle

device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
warnings.filterwarnings('ignore')
# ===================== Configuration Parameters =====================
import sys
model_name = "esm2+esm3+prott5+fpocket"
print(f"使用的模型名称: {model_name}")
data_dir = f'./data/{model_name}'
base_save_dir = f"./save"
# ===================================================


class FeatureDataset(Dataset):

    def __init__(self, X, y=None):
        self.X = torch.FloatTensor(X)  # [n_samples, input_dim]
        self.y = torch.LongTensor(y) if y is not None else None

    def __len__(self):
        return len(self.X)  

    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


class GlobalContextTransformer(nn.Module):
    """全局上下文Transformer"""

    def __init__(self, input_dim=525, d_model=512, nhead=8, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model  

        self.feature_proj = nn.Linear(input_dim, d_model)

        self.pos_encoding = nn.Parameter(torch.randn(1, 10000, d_model))  # 支持最多10000个样本

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 上下文融合层（全局+局部特征融合）
        self.global_context_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),  # 全局编码 + 局部特征
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, input_dim)  # 映射回原525维特征
        )

        self.cls_head = nn.Linear(d_model, 2)

    def forward(self, x):
        """
        x: [batch_size, input_dim] → 批次输入
        返回：
            x_enhanced: [batch_size, input_dim] 增强特征
            cls_logits: [batch_size, 2] 分类预测
        """
        batch_size = x.shape[0]

        # 维度映射：[B, 525] → [B, 512]
        x_proj = self.feature_proj(x)  # [B, 512]

        # 添加位置编码：[B, 512] → [B, 1, 512]（转为序列格式）
        x_proj_seq = x_proj.unsqueeze(1)  # [B, 1, 512]
        x_proj_seq = x_proj_seq + self.pos_encoding[:, :1, :]  # 每个样本是1个token

        # Transformer全局编码：[B, 1, 512] → [B, 1, 512]
        x_global_seq = self.transformer_encoder(x_proj_seq)
        x_global = x_global_seq.squeeze(1)  # [B, 512]

        # 全局+局部融合：[B, 512*2] → [B, 525]
        x_fused = torch.cat([x_global, x_proj], dim=1)  # [B, 1024]
        x_enhanced = self.global_context_fusion(x_fused)  # [B, 525]

        # 分类头：[B, 2]
        cls_logits = self.cls_head(x_global)  # [B, 2]

        return x_enhanced, cls_logits


class GlobalContextFeatureFuser(BaseEstimator, TransformerMixin):

    def __init__(self, input_dim=525, d_model=512, nhead=8, num_layers=2,
                 lr=1e-3, epochs=50, batch_size=64, dropout=0.1, random_state=42):
        self.input_dim = input_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size  # 改为64（适配批次训练）
        self.dropout = dropout
        self.random_state = random_state
        self.model = None
        self.device = device

    def fit(self, X, y=None):
        """
        训练全局上下文融合器（修复维度匹配）
        X: [n_samples, 525] 特征矩阵
        y: [n_samples] 标签
        """
        torch.manual_seed(self.random_state)
        self.model = GlobalContextTransformer(
            input_dim=self.input_dim,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dropout=self.dropout
        ).to(self.device)

        dataset = FeatureDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        criterion_cls = nn.CrossEntropyLoss()
        criterion_mse = nn.MSELoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.9)

        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            for batch_X, batch_y in dataloader:
                # batch_X: [64, 525], batch_y: [64]
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()

                # 前向传播：增强特征 + 分类logits
                x_enhanced, cls_logits = self.model(batch_X)

                # 修复：损失计算维度匹配
                loss_cls = criterion_cls(cls_logits, batch_y) if y is not None else 0.0
                loss_mse = criterion_mse(x_enhanced, batch_X)  # 重构原特征（[64,525]）
                loss = 0.7 * loss_cls + 0.3 * loss_mse

                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            scheduler.step()
            if (epoch + 1) % 10 == 0:
                avg_loss = total_loss / len(dataloader)
                print(f"  Global Context Training Epoch {epoch + 1}/{self.epochs}, Loss: {avg_loss:.4f}")

        return self

    def transform(self, X):
        """
        生成全局上下文增强特征
        X: [n_samples, 525] → [n_samples, 1050]（原特征+增强特征）
        """
        self.model.eval()
        dataset = FeatureDataset(X)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        fused_features = []
        with torch.no_grad():
            for batch_X in dataloader:
                batch_X = batch_X.to(self.device)
                x_enhanced, _ = self.model(batch_X)
                fused_features.append(x_enhanced.cpu().numpy())

        # 拼接原特征 + 增强特征（525+525=1050维）
        X_enhanced = np.concatenate(fused_features, axis=0)
        X_combined = np.hstack([X, X_enhanced])  # [n_samples, 1050]
        return X_combined


# ================== 原有配置/函数（完全不变） ==================
BASE_MODELS = [

    ('elasticnet', LogisticRegression(
        penalty='elasticnet', solver='saga',
        l1_ratio=0.5, max_iter=2000, random_state=42, class_weight='balanced'
    )),
    ('balanced_rf', BalancedRandomForestClassifier(
        n_estimators=100,
        sampling_strategy='all',
        replacement=True,
        bootstrap=False,
        random_state=42
    )),
    ('extratrees', ExtraTreesClassifier(n_estimators=100, random_state=42)),
    # ('balanced_bagging', BalancedBaggingClassifier(
    #     n_estimators=100,
    #     sampling_strategy='all',
    #     replacement=True,
    #     random_state=42
    # )),
    ('rusboost', RUSBoostClassifier(
        n_estimators=100,
        sampling_strategy='all',
        random_state=42
    )),
    ('xgb', XGBClassifier(
         n_estimators=150,
         learning_rate=0.05,
         max_depth=6,
         random_state=42,
         use_label_encoder=False,
         eval_metric='logloss'
     )),
    #('lgbm', LGBMClassifier(
    #    n_estimators=150,
    #    learning_rate=0.05,
    #    max_depth=6,
    #    random_state=42,
    #    boosting_type='gbdt',
    #    objective='binary',
    #    metric='binary_logloss',
    #    verbose=-1
    #)),
    ('mlp', MLPClassifier(
        hidden_layer_sizes=(100, 50),
        activation='relu',
        alpha=0.001,
        learning_rate='adaptive',
        max_iter=500,
        early_stopping=True,
        random_state=42
    ))
]


def create_ensemble_model():
    return VotingClassifier(
        estimators=BASE_MODELS,
        voting='soft',
        n_jobs=-1
    )


def load_features(feature_dir):
    all_data = []
    feature_names = None
    train_list = pd.read_csv('./ASBench_Core_Diversity_Set.csv')

    pocket_to_pdbid = {}
    for file in os.listdir(feature_dir):
        pdbid = file.replace("_combined_features.csv", "")
        if file.endswith('_combined_features.csv') and pdbid in list(train_list['PDBID']):
            df = pd.read_csv(os.path.join(feature_dir, file))
            if feature_names is None:
                feature_names = df.drop(['pocket_name', 'label'], axis=1).columns.tolist()

            for pocket_name in df['pocket_name']:
                pocket_to_pdbid[pocket_name] = pdbid

            all_data.append(df)

    full_data = pd.concat(all_data, ignore_index=True)
    return full_data, feature_names, pocket_to_pdbid


def standardize_data(X):
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler


def create_balanced_groups_for_3_ensembles(X_train, y_train, groups_train, n_ensembles=3, random_state=42):
    np.random.seed(random_state)

    df = pd.DataFrame({'pdbid': groups_train, 'label': y_train, 'index': np.arange(len(y_train))})
    pos_indices = df[df['label'] == 1]['index'].values
    neg_indices = df[df['label'] == 0]['index'].values

    n_pos = len(pos_indices)
    n_neg = len(neg_indices)

    print(f"  Positive samples: {n_pos}, Negative samples: {n_neg}")
    print(f"  Creating {n_ensembles} balanced groups for ensemble models")

    groups_dict = {i: [] for i in range(n_ensembles)}
    for ensemble_idx in range(n_ensembles):
        shuffled_pos = pos_indices.copy()
        np.random.shuffle(shuffled_pos)
        groups_dict[ensemble_idx].extend(shuffled_pos)

    np.random.shuffle(neg_indices)
    if n_neg >= n_ensembles:
        chunk_size = n_neg // n_ensembles
        remainder = n_neg % n_ensembles
        start = 0
        for ensemble_idx in range(n_ensembles):
            end = start + chunk_size + (1 if ensemble_idx < remainder else 0)
            ensemble_neg_indices = neg_indices[start:end]
            groups_dict[ensemble_idx].extend(ensemble_neg_indices)
            start = end
    else:
        for ensemble_idx in range(n_ensembles):
            n_neg_per_ensemble = max(1, n_neg // n_ensembles)
            ensemble_neg_indices = np.random.choice(neg_indices, size=n_neg_per_ensemble, replace=True)
            groups_dict[ensemble_idx].extend(list(set(ensemble_neg_indices)))

    for ensemble_idx in range(n_ensembles):
        group_indices = np.array(groups_dict[ensemble_idx])
        np.random.shuffle(group_indices)
        groups_dict[ensemble_idx] = group_indices

        group_labels = y_train[group_indices]
        n_pos_in_group = np.sum(group_labels == 1)
        n_neg_in_group = np.sum(group_labels == 0)

        print(f"  Ensemble {ensemble_idx + 1}: {len(group_indices)} samples "
              f"({n_pos_in_group} pos, {n_neg_in_group} neg), "
              f"pos ratio: {n_pos_in_group / len(group_indices):.3f}, "
              f"neg:pos ratio: {n_neg_in_group / n_pos_in_group:.1f}:1")

    return groups_dict


def select_features(X, y, feature_names, groups):
    selector = RFECV(
        estimator=RandomForestClassifier(n_estimators=100, random_state=42),
        step=0.1,
        cv=GroupKFold(n_splits=10),
        scoring='roc_auc',
        min_features_to_select=10,
        n_jobs=-1
    )
    selector.fit(X, y, groups=groups)
    return selector.support_


def find_optimal_threshold(y_true, y_prob, method='youden'):
    if method == 'f1':
        from sklearn.metrics import f1_score
        thresholds = np.linspace(0.01, 0.99, 99)
        f1_scores = []
        for thresh in thresholds:
            y_pred = (y_prob >= thresh).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            f1_scores.append(f1)
        optimal_idx = np.argmax(f1_scores)
        return thresholds[optimal_idx]
    elif method == 'youden':
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        youden_idx = np.argmax(tpr - fpr)
        return thresholds[youden_idx]
    elif method == 'cost_sensitive':
        fp_cost = 2.0
        fn_cost = 1.0
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        n_pos = np.sum(y_true == 1)
        n_neg = np.sum(y_true == 0)
        total_costs = (1 - tpr) * n_pos * fn_cost + fpr * n_neg * fp_cost
        optimal_idx = np.argmin(total_costs)
        return thresholds[optimal_idx]
    elif method == 'precision_based':
        from sklearn.metrics import precision_score, recall_score
        min_precision = 0.6
        thresholds = np.linspace(0.01, 0.99, 99)
        best_threshold = 0.5
        best_recall = 0
        for thresh in thresholds:
            y_pred = (y_prob >= thresh).astype(int)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            if precision >= min_precision and recall > best_recall:
                best_recall = recall
                best_threshold = thresh
        if best_recall == 0:
            return find_optimal_threshold(y_true, y_prob, method='f1')
        return best_threshold
    elif method == 'f2':
        from sklearn.metrics import fbeta_score
        thresholds = np.linspace(0.01, 0.99, 99)
        f2_scores = []
        for thresh in thresholds:
            y_pred = (y_prob >= thresh).astype(int)
            f2 = fbeta_score(y_true, y_pred, beta=2, zero_division=0)
            f2_scores.append(f2)
        optimal_idx = np.argmax(f2_scores)
        return thresholds[optimal_idx]
    else:
        return find_optimal_threshold(y_true, y_prob, method='f1')


def evaluate_model(y_true, y_pred_prob):
    threshold = find_optimal_threshold(y_true, y_pred_prob)
    y_pred = (y_pred_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_pred_prob)
    aupr = auc(recall_curve, precision_curve)
    acc = accuracy_score(y_true, y_pred)

    return {
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'specificity': tn / (tn + fp) if (tn + fp) else 0,
        'mcc': matthews_corrcoef(y_true, y_pred),
        'auc': roc_auc_score(y_true, y_pred_prob),
        'aupr': aupr,
        'acc': acc,
        'threshold': threshold
    }


def print_final_report(results, name):
    print(f"\n===== {name} Final Performance =====")
    print(f"{'Metric':<12} {'Mean':<8} {'Std':<8}")
    for metric in ['precision', 'recall', 'specificity', 'auc', 'aupr', 'acc', 'mcc', 'threshold']:
        values = [r[metric] for r in results]
        print(f"{metric.capitalize():<12} {np.mean(values):.3f} ± {np.std(values):.3f}")



def train_3_ensemble_models(X_train, y_train, groups_train, n_ensembles=3, fuser=None):
    print(f"  Creating {n_ensembles} balanced groups for ensemble models...")
    groups_dict = create_balanced_groups_for_3_ensembles(X_train, y_train, groups_train, n_ensembles)

    ensemble_models = []
    ensemble_scalers = []
    ensemble_groups = []

    for ensemble_idx in range(n_ensembles):
        print(f"  Training ensemble model {ensemble_idx + 1}/{n_ensembles}...")
        group_indices = groups_dict[ensemble_idx]
        X_group = X_train[group_indices]
        y_group = y_train[group_indices]


        if fuser is not None:
            print(f"    Enhancing features with Global Context Transformer (ensemble {ensemble_idx + 1})...")
            X_group = fuser.fit_transform(X_group, y_group)


        scaler = StandardScaler().fit(X_group)
        X_group_scaled = scaler.transform(X_group)


        ensemble_model = create_ensemble_model()
        ensemble_model.fit(X_group_scaled, y_group)

        ensemble_models.append(ensemble_model)
        ensemble_scalers.append(scaler)
        ensemble_groups.append(group_indices)


        y_prob_ensemble = ensemble_model.predict_proba(X_group_scaled)[:, 1]
        metrics_ensemble = evaluate_model(y_group, y_prob_ensemble)
        print(f"    Ensemble {ensemble_idx + 1}: AUC = {metrics_ensemble['auc']:.3f}, "
              f"Acc = {metrics_ensemble['acc']:.3f}, "
              f"{len(X_group)} samples ({np.sum(y_group == 1)} pos, {np.sum(y_group == 0)} neg)")

    return ensemble_models, ensemble_scalers, ensemble_groups


def validate_with_3_ensembles(ensemble_models, ensemble_scalers, X_val, y_val, fuser=None):
    ensemble_predictions = []

    for i, (ensemble_model, scaler) in enumerate(zip(ensemble_models, ensemble_scalers)):
        X_val_enhanced = fuser.transform(X_val) if fuser is not None else X_val
        X_val_scaled = scaler.transform(X_val_enhanced)

        y_prob_ensemble = ensemble_model.predict_proba(X_val_scaled)[:, 1]
        ensemble_predictions.append(y_prob_ensemble)

        auc_ensemble = roc_auc_score(y_val, y_prob_ensemble)
        print(f"    Ensemble {i + 1}: AUC = {auc_ensemble:.3f}")

    final_predictions = np.mean(ensemble_predictions, axis=0)
    final_metrics = evaluate_model(y_val, final_predictions)

    return final_predictions, final_metrics


def save_final_model(ensemble_models, ensemble_scalers, feature_mask, feature_names,
                     selected_features, mean_threshold, optimal_thresholds, save_path, scaler, fuser=None):
    final_model = {
        'ensemble_models': ensemble_models,
        'ensemble_scalers': ensemble_scalers,
        'feature_mask': feature_mask,
        'feature_names': feature_names,
        'selected_features': selected_features,
        'n_ensembles': len(ensemble_models),
        'model_type': '3_ensemble_ensemble_with_global_context_transformer',
        'optimal_thresholds': optimal_thresholds,
        'mean_threshold': mean_threshold,
        'scaler': scaler,
        'feature_fuser': fuser
    }

    joblib.dump(final_model, save_path)
    print(f"Final model (with Global Context Transformer) saved to: {save_path}")

    return final_model


def predict_with_final_model(final_model, X_new):
    ensemble_models = final_model['ensemble_models']
    ensemble_scalers = final_model['ensemble_scalers']
    feature_mask = final_model['feature_mask']
    n_ensembles = final_model['n_ensembles']
    fuser = final_model.get('feature_fuser')

    X_selected = X_new[:, feature_mask]
    if fuser is not None:
        X_selected = fuser.transform(X_selected)

    ensemble_predictions = []
    for i in range(n_ensembles):
        X_scaled = ensemble_scalers[i].transform(X_selected)
        y_prob = ensemble_models[i].predict_proba(X_scaled)[:, 1]
        ensemble_predictions.append(y_prob)

    final_predictions = np.mean(ensemble_predictions, axis=0)
    return final_predictions



def main():

    print("Loading data......")

    dir_name = os.path.basename(data_dir)
    if dir_name.startswith('combined_features_'):
        model_suffix = dir_name.replace('combined_features_', '')
    else:
        model_suffix = dir_name

    full_data, feature_names, pocket_to_pdbid = load_features(data_dir)
    full_data['pdbid'] = full_data['pocket_name'].str.split('_').str[0]

    X = full_data.drop(['pocket_name', 'label', 'pdbid'], axis=1).values
    y = full_data['label'].values.astype(int)
    groups = full_data['pdbid'].values
    pocket_names = full_data['pocket_name'].values


    print("\nData standardization and feature selection......")
    X_scaled, scaler = standardize_data(X)
    feature_mask = select_features(X_scaled, y, feature_names, groups)
    X_selected = X_scaled[:, feature_mask]
    selected_features = np.array(feature_names)[feature_mask].tolist()
    print(f"\nFinal selected features ({len(selected_features)}个):\n{selected_features}")


    input_dim = X_selected.shape[1] 

    fuser = GlobalContextFeatureFuser(
        input_dim=input_dim,
        d_model=256,  
        nhead=4,
        num_layers=2,
        lr=1e-3,
        epochs=30,
        batch_size=64,
        random_state=42
    )

 
    ensemble_all_results = []
    optimal_thresholds = []
    all_ensemble_models = []
    all_ensemble_scalers = []
    all_ensemble_groups = []

    print("\n\n===== Starting 5-Fold Cross-Validation (with Global Context Transformer) =====")
    print("Each fold: 4 parts for training, 1 part for validation")
    print("Training: 3 ensemble models (with Global Context feature enhancement)")
    print("Validation: Soft voting of 3 ensemble models")

    n_folds = 5
    group_kfold = GroupKFold(n_splits=n_folds)

    for fold_idx, (train_idx, val_idx) in enumerate(group_kfold.split(X_selected, y, groups=groups)):
        print(f"\n\n===== Fold {fold_idx + 1}/{n_folds} =====")
        print(f"Training samples: {len(train_idx)}, Validation samples: {len(val_idx)}")

        X_train, X_val = X_selected[train_idx], X_selected[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        groups_train, groups_val = groups[train_idx], groups[val_idx]

        print(f"\n1. Training 3 ensemble models on training set (with Global Context Transformer)...")
        ensemble_models, ensemble_scalers, ensemble_groups = train_3_ensemble_models(
            X_train, y_train, groups_train, n_ensembles=3, fuser=fuser
        )

        all_ensemble_models.append(ensemble_models)
        all_ensemble_scalers.append(ensemble_scalers)
        all_ensemble_groups.append(ensemble_groups)

        print(f"\n2. Validating on validation set (soft voting + Global Context)...")
        ensemble_pred, ensemble_metrics = validate_with_3_ensembles(
            ensemble_models, ensemble_scalers, X_val, y_val, fuser=fuser
        )

        ensemble_all_results.append(ensemble_metrics)
        optimal_thresholds.append(ensemble_metrics['threshold'])

        print(f"\nFold {fold_idx + 1} Validation Results:")
        print(f"  Precision:  {ensemble_metrics['precision']:.3f}")
        print(f"  Recall:     {ensemble_metrics['recall']:.3f}")
        print(f"  Specificity:{ensemble_metrics['specificity']:.3f}")
        print(f"  AUC:        {ensemble_metrics['auc']:.3f}")
        print(f"  AUPR:       {ensemble_metrics['aupr']:.3f}")
        print(f"  ACC:        {ensemble_metrics['acc']:.3f}")
        print(f"  MCC:        {ensemble_metrics['mcc']:.3f}")
        print(f"  Threshold:  {ensemble_metrics['threshold']:.3f}")

    print_final_report(ensemble_all_results, "3-Ensemble Model with Global Context Transformer (5-Fold CV)")

    mean_threshold = np.mean(optimal_thresholds)
    print(f"\nAverage threshold from 5-fold CV: {mean_threshold:.4f}")
    print(f"Thresholds per fold: {optimal_thresholds}")

    print("\n\n===== Saving Models and Results =====")
    save_dir = base_save_dir
    results_dir = os.path.join(save_dir, "results")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    print("\nTraining final 3-ensemble model on full dataset (with Global Context Transformer)...")
    final_ensemble_models, final_ensemble_scalers, final_ensemble_groups = train_3_ensemble_models(
        X_selected, y, groups, n_ensembles=3, fuser=fuser
    )

    model_name = f"AlloPED-pocket_3ensemble_global_context_{model_suffix}"
    save_path = os.path.join(save_dir, f"{model_name}.pkl")
    scaler = StandardScaler().fit(X)

    final_model = save_final_model(
        final_ensemble_models,
        final_ensemble_scalers,
        feature_mask,
        feature_names,
        selected_features,
        mean_threshold,
        optimal_thresholds,
        save_path,
        scaler,
        fuser=fuser
    )

    results_file = os.path.join(results_dir, f"{model_name}.txt")
    with open(results_file, 'w') as f:
        f.write(f"Training Results for {model_name}\n")
        f.write("=" * 50 + "\n")
        f.write(f"Data directory: {data_dir}\n")
        f.write(f"Training date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total samples: {len(X)}\n")
        f.write(f"Positive samples: {np.sum(y == 1)} ({np.sum(y == 1) / len(y):.1%})\n")
        f.write(f"Negative samples: {np.sum(y == 0)} ({np.sum(y == 0) / len(y):.1%})\n")
        f.write(f"Imbalance ratio: 1:{np.sum(y == 0) / np.sum(y == 1):.1f}\n")
        f.write(f"Selected features: {len(selected_features)}\n")
        f.write(
            f"Global Context Transformer Config: d_model={fuser.d_model}, nhead={fuser.nhead}, num_layers={fuser.num_layers}\n")
        f.write(f"5-Fold Cross-Validation Results:\n")
        f.write("-" * 30 + "\n")
        f.write("Model Architecture: 3-Ensemble + Global Context Transformer\n")
        f.write("Each ensemble model trained on global context enhanced features\n")
        f.write("Final prediction: Soft voting of 3 ensemble models\n")
        f.write("\n")

        for fold_idx, metrics in enumerate(ensemble_all_results, 1):
            f.write(f"Fold {fold_idx}:\n")
            for metric, value in metrics.items():
                f.write(f"  {metric}: {value:.4f}\n")
            f.write("\n")

        f.write("\nSummary Statistics (Mean ± Std):\n")
        f.write("-" * 30 + "\n")
        for metric in ['precision', 'recall', 'specificity', 'auc', 'aupr', 'acc', 'mcc', 'threshold']:
            values = [r[metric] for r in ensemble_all_results]
            mean_val = np.mean(values)
            std_val = np.std(values)
            f.write(f"{metric.capitalize():<12}: {mean_val:.3f} ± {std_val:.3f}\n")

        f.write(f"\nRecommended threshold: {mean_threshold:.4f}\n")
        f.write("\nModel Architecture Details:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Number of ensemble models: 3\n")
        f.write(f"Base models per ensemble: {len(BASE_MODELS)}\n")
        f.write(f"Global Context Transformer: Yes\n")
        f.write(f"Enhanced feature dimension: {input_dim * 2}\n")
        f.write("\nBase model types:\n")
        for i, (name, _) in enumerate(BASE_MODELS, 1):
            f.write(f"  {i:2d}. {name}\n")
        f.write(f"\nSelected Features ({len(selected_features)}):\n")
        f.write("-" * 30 + "\n")
        for i, feature in enumerate(selected_features, 1):
            f.write(f"{i:2d}. {feature}\n")

    print(f"Training results saved to: {results_file}")

    cv_results_df = pd.DataFrame(ensemble_all_results)
    cv_results_df['fold'] = range(1, len(ensemble_all_results) + 1)
    cols = ['fold'] + [col for col in cv_results_df.columns if col != 'fold']
    cv_results_df = cv_results_df[cols]
    csv_path = os.path.join(results_dir, f"{model_name}_cv_results.csv")
    cv_results_df.to_csv(csv_path, index=False)
    print(f"Cross-validation results saved to: {csv_path}")

    print("\nAnalyzing feature importance...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_selected, y)
    feature_importance = pd.DataFrame({
        'feature': selected_features,
        'importance': rf_model.feature_importances_
    })
    feature_importance = feature_importance.sort_values('importance', ascending=False)
    importance_path = os.path.join(results_dir, f"{model_name}_feature_importance.csv")
    feature_importance.to_csv(importance_path, index=False)
    print(f"Feature importance saved to: {importance_path}")

    print("\nAll files saved successfully!")


if __name__ == "__main__":
    main()
