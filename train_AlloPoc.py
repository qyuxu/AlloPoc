import os
os.environ['SCIPY_ARRAY_API'] = '1'
os.environ['SKLEARN_ARRAY_API'] = '1'

from catboost import CatBoostClassifier
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import clone
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier, RUSBoostClassifier, BalancedBaggingClassifier
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    precision_score, recall_score, confusion_matrix,
    matthews_corrcoef, roc_auc_score, roc_curve, precision_recall_curve, auc, accuracy_score, f1_score
)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from imblearn.ensemble import BalancedRandomForestClassifier, RUSBoostClassifier
from lightgbm import LGBMClassifier
import joblib
import sys
import logging
from datetime import datetime
from sklearn.ensemble import VotingClassifier, ExtraTreesClassifier, RandomForestClassifier, StackingClassifier
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')

# Use cuda:1 when multiple GPUs are present, otherwise fall back to cuda:0 or cpu
DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu"))

N_ENSEMBLE = 3

model_name = sys.argv[1] if len(sys.argv) > 1 else "default_model"

THRESHOLD_METHOD = 'youden'

data_dir = f'./data/{model_name}'
base_save_dir = f"./output/{N_ENSEMBLE}_Ensemble"

os.makedirs(base_save_dir, exist_ok=True)
log_file = os.path.join(base_save_dir, f"training_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(sys.stdout)
    ]
)
logging.info(f"使用的模型名称: {model_name}")
logging.info(f"使用的阈值寻找方法: {THRESHOLD_METHOD}")
logging.info(f"全局集成模型数量 N_ENSEMBLE: {N_ENSEMBLE}")
logging.info(f"================ GPU 状态检查: 深度学习设备 {DEVICE} ================")


# Dual-branch multimodal VAE: separate encoders for PLM and fpocket features
class DualBranchVAE(nn.Module):
    def __init__(self, plm_dim, fp_dim, hidden_dim=128, latent_dim=64):
        super(DualBranchVAE, self).__init__()
        self.plm_dim = plm_dim
        self.fp_dim = fp_dim
        self.dropout = nn.Dropout(0.2)

        self.enc_plm = nn.Sequential(
            nn.Linear(plm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.enc_fp = nn.Sequential(
            nn.Linear(fp_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU()
        )

        fused_dim = hidden_dim + (hidden_dim // 2)
        self.fc_mu = nn.Linear(fused_dim, latent_dim)
        self.fc_logvar = nn.Linear(fused_dim, latent_dim)

        self.dec_fused = nn.Sequential(
            nn.Linear(latent_dim, fused_dim),
            nn.LayerNorm(fused_dim),
            nn.GELU()
        )

        self.dec_plm = nn.Linear(fused_dim, plm_dim)
        self.dec_fp = nn.Linear(fused_dim, fp_dim)

    def encode(self, x_plm, x_fp):
        x_plm = self.dropout(x_plm)
        h_plm = self.enc_plm(x_plm)
        h_fp = self.enc_fp(x_fp)
        h_fused = torch.cat([h_plm, h_fp], dim=1)
        return self.fc_mu(h_fused), self.fc_logvar(h_fused)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h_fused = self.dec_fused(z)
        recon_plm = self.dec_plm(h_fused)
        recon_fp = self.dec_fp(h_fused)
        return recon_plm, recon_fp

    def forward(self, x_plm, x_fp):
        mu, logvar = self.encode(x_plm, x_fp)
        z = self.reparameterize(mu, logvar)
        recon_plm, recon_fp = self.decode(z)
        return recon_plm, recon_fp, mu, logvar


# Latent-space perturbation augmenter with GPU-accelerated nearest-neighbour safety filter
class DeepVAEAugmenter:
    def __init__(self, plm_indices, fp_indices, target_ratio=0.4, epochs=150, batch_size=32, lr=1e-3, random_state=42):
        self.target_ratio = target_ratio
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.latent_dim = 64
        self.device = DEVICE

        self.plm_idx = plm_indices
        self.fp_idx = fp_indices

        torch.manual_seed(random_state)
        np.random.seed(random_state)

    def fit_resample(self, X, y):
        X_pos = X[y == 1]
        X_neg = X[y == 0]

        n_target_pos = int(len(X_neg) * self.target_ratio)
        n_gen = n_target_pos - len(X_pos)

        if n_gen <= 0:
            return X, y

        logging.info(f"      [VAE] 开始训练，目标生成 {n_gen} 个正样本。")

        X_pos_plm = X_pos[:, self.plm_idx]
        X_pos_fp = X_pos[:, self.fp_idx]

        vae = DualBranchVAE(plm_dim=len(self.plm_idx), fp_dim=len(self.fp_idx), latent_dim=self.latent_dim).to(self.device)
        optimizer = optim.AdamW(vae.parameters(), lr=self.lr, weight_decay=1e-4)

        X_pos_plm_tensor = torch.FloatTensor(X_pos_plm).to(self.device)
        X_pos_fp_tensor = torch.FloatTensor(X_pos_fp).to(self.device)

        dataset = TensorDataset(X_pos_plm_tensor, X_pos_fp_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        vae.train()
        for epoch in range(self.epochs):
            beta = min(0.07, 0.07 * (epoch / (self.epochs * 0.4)))
            epoch_loss = 0

            for batch_plm, batch_fp in dataloader:
                optimizer.zero_grad()
                recon_plm, recon_fp, mu, logvar = vae(batch_plm, batch_fp)

                mse_plm = F.mse_loss(recon_plm, batch_plm)
                cos_plm = 1 - F.cosine_similarity(recon_plm, batch_plm).mean()
                loss_plm = mse_plm + 0.5 * cos_plm
                loss_fp = F.l1_loss(recon_fp, batch_fp)
                KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

                loss = loss_plm + loss_fp + beta * KLD

                loss.backward()
                torch.nn.utils.clip_grad_norm_(vae.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_loss += loss.item()

            if (epoch + 1) % 50 == 0 or epoch == 0:
                logging.info(f"        -> Epoch [{epoch+1}/{self.epochs}] Loss: {epoch_loss/len(dataloader):.4f} | Beta: {beta:.4f}")

        vae.eval()

        n_generate_raw = n_gen * 5

        with torch.no_grad():
            mu_real, logvar_real = vae.encode(X_pos_plm_tensor, X_pos_fp_tensor)

            idx_choice = torch.randint(0, len(mu_real), (n_generate_raw,)).to(self.device)
            chosen_mu = mu_real[idx_choice]
            chosen_logvar = logvar_real[idx_choice]

            std = torch.exp(0.5 * chosen_logvar) * 0.4
            eps = torch.randn_like(std)
            z = chosen_mu + eps * std

            gen_plm, gen_fp = vae.decode(z)
            gen_plm = gen_plm.cpu().numpy()
            gen_fp = gen_fp.cpu().numpy()

        X_gen_raw = np.zeros((n_generate_raw, X.shape[1]))
        X_gen_raw[:, self.plm_idx] = gen_plm
        X_gen_raw[:, self.fp_idx] = gen_fp

        # GPU-accelerated pairwise distance computation for safety filtering
        t_X_gen = torch.tensor(X_gen_raw, dtype=torch.float32, device=self.device)
        t_X_pos = torch.tensor(X_pos, dtype=torch.float32, device=self.device)
        t_X_neg = torch.tensor(X_neg, dtype=torch.float32, device=self.device)

        dist_pos_matrix = torch.cdist(t_X_gen, t_X_pos)
        dist_neg_matrix = torch.cdist(t_X_gen, t_X_neg)

        dist_to_pos_gpu, _ = torch.min(dist_pos_matrix, dim=1)
        dist_to_neg_gpu, _ = torch.min(dist_neg_matrix, dim=1)

        dist_to_pos = dist_to_pos_gpu.cpu().numpy()
        dist_to_neg = dist_to_neg_gpu.cpu().numpy()

        safety_scores = dist_to_neg.flatten() / (dist_to_pos.flatten() + 1e-8)

        safe_indices = np.argsort(safety_scores)[::-1][:n_gen]
        X_gen = X_gen_raw[safe_indices]

        logging.info(f"      [VAE] 过滤完成：选择样本平均正样本距离 {dist_to_pos[safe_indices].mean():.3f}, 负样本距离 {dist_to_neg[safe_indices].mean():.3f}")

        X_combined = np.vstack([X, X_gen])
        y_combined = np.hstack([y, np.ones(n_gen, dtype=y.dtype)])

        idx = np.random.permutation(len(y_combined))
        logging.info(f"      [VAE] 生成完毕，当前训练集总样本数: {len(y_combined)}")
        return X_combined[idx], y_combined[idx]


BASE_MODELS = [
    ('Catboost', CatBoostClassifier(
        verbose=0, random_state=42
    )),
    ('ElasticNet', LogisticRegression(
        penalty='elasticnet', solver='saga',
        l1_ratio=0.5, max_iter=2000, random_state=42, class_weight='balanced',
    )),
    ('BalancedRF', BalancedRandomForestClassifier(
        n_estimators=100,
        sampling_strategy='all',
        replacement=True,
        bootstrap=False,
        random_state=42,
    )),
    ('RUSBoost', RUSBoostClassifier(
        n_estimators=100,
        sampling_strategy='all',
        random_state=42
    )),
    ('MLP', MLPClassifier(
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
    return StackingClassifier(
        estimators=BASE_MODELS,
        final_estimator=LogisticRegression(penalty='l2', C=1.0, class_weight='balanced', max_iter=1000, n_jobs=-1),
        cv=5,
        n_jobs=2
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
    return pd.concat(all_data, ignore_index=True), feature_names, pocket_to_pdbid

def create_balanced_groups_for_3_ensembles(X_train, y_train, groups_train, random_state=42):
    np.random.seed(random_state)
    df = pd.DataFrame({'pdbid': groups_train, 'label': y_train, 'index': np.arange(len(y_train))})
    pos_indices = df[df['label'] == 1]['index'].values
    neg_indices = df[df['label'] == 0]['index'].values

    groups_dict = {i: [] for i in range(N_ENSEMBLE)}
    for ensemble_idx in range(N_ENSEMBLE):
        shuffled_pos = pos_indices.copy()
        np.random.shuffle(shuffled_pos)
        groups_dict[ensemble_idx].extend(shuffled_pos)

    np.random.shuffle(neg_indices)
    if len(neg_indices) >= N_ENSEMBLE:
        chunk_size = len(neg_indices) // N_ENSEMBLE
        remainder = len(neg_indices) % N_ENSEMBLE
        start = 0
        for ensemble_idx in range(N_ENSEMBLE):
            end = start + chunk_size + (1 if ensemble_idx < remainder else 0)
            groups_dict[ensemble_idx].extend(neg_indices[start:end])
            start = end
    else:
        for ensemble_idx in range(N_ENSEMBLE):
            n_neg_per_ensemble = max(1, len(neg_indices) // N_ENSEMBLE)
            groups_dict[ensemble_idx].extend(list(set(np.random.choice(neg_indices, size=n_neg_per_ensemble, replace=True))))

    for ensemble_idx in range(N_ENSEMBLE):
        group_indices = np.array(groups_dict[ensemble_idx])
        np.random.shuffle(group_indices)
        groups_dict[ensemble_idx] = group_indices

    return groups_dict

def select_features(X, y, feature_names, groups, use_selection=True):
    if not use_selection:
        return np.ones(X.shape[1], dtype=bool)

    logging.info("  [特征筛选] 使用 RF + ROC_AUC 进行全局特征筛选...")
    estimator = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1)
    selector = RFECV(
        estimator=estimator,
        step=0.05,
        cv=GroupKFold(n_splits=5),
        scoring='roc_auc',
        min_features_to_select=100,
        n_jobs=2
    )
    selector.fit(X, y, groups=groups)
    logging.info(f"  [特征筛选完成] 原始特征数: {X.shape[1]}, 保留特征数: {np.sum(selector.support_)}")
    return selector.support_

def evaluate_model(y_true, y_pred_prob, method='f1'):
    if method == 'f1':
        precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_true, y_pred_prob)
        f1_scores = 2 * (precision_curve * recall_curve) / (precision_curve + recall_curve + 1e-8)
        f1_scores = f1_scores[:-1]
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = pr_thresholds[optimal_idx] if len(pr_thresholds) > 0 else 0.5
    elif method == 'youden':
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_pred_prob)
        youden_index = tpr - fpr
        optimal_idx = np.argmax(youden_index)
        optimal_threshold = roc_thresholds[optimal_idx]
    else:
        raise ValueError("不支持的阈值方法，请选择 'f1' 或 'youden'")

    optimal_threshold = np.clip(optimal_threshold, 0.0, 1.0)
    optimal_threshold = 0.5

    y_pred = (y_pred_prob >= optimal_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    precision_curve_out, recall_curve_out, _ = precision_recall_curve(y_true, y_pred_prob)

    return {
        'auc': roc_auc_score(y_true, y_pred_prob),
        'aupr': auc(recall_curve_out, precision_curve_out),
        'mcc': matthews_corrcoef(y_true, y_pred),
        'acc': accuracy_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'specificity': tn / (tn + fp) if (tn + fp) else 0,
        'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
        'threshold': optimal_threshold
    }

def print_metrics_table(results, name):
    logging.info(f"\n===== {name} Final Performance =====")
    metric_order = ['auc', 'aupr', 'mcc', 'acc', 'f1', 'precision', 'recall', 'specificity', 'tp', 'fp', 'tn', 'fn', 'threshold']
    header = f"{'Metric':<12} {'Mean':<10} {'Std':<10}"
    logging.info(header)
    logging.info("-" * 35)
    for m in metric_order:
        vals = [r[m] for r in results]
        if m in ['tp', 'fp', 'tn', 'fn']:
            logging.info(f"{m.upper():<12} {np.mean(vals):>8.1f}   {np.std(vals):>8.1f}")
        else:
            logging.info(f"{m.capitalize():<12} {np.mean(vals):>8.3f}   {np.std(vals):>8.3f}")

def train_3_ensemble_models(X_train, y_train, groups_train, plm_indices, fp_indices, threshold_method='f1'):
    groups_dict = create_balanced_groups_for_3_ensembles(X_train, y_train, groups_train)
    models, scalers = [], []

    for idx in range(N_ENSEMBLE):
        logging.info(f"    -> 正在训练 Ensemble {idx + 1}/{N_ENSEMBLE} ...")
        X_group, y_group = X_train[groups_dict[idx]], y_train[groups_dict[idx]]

        scaler = StandardScaler().fit(X_group)
        X_group_scaled = scaler.transform(X_group)

        vae_augmenter = DeepVAEAugmenter(
            plm_indices=plm_indices,
            fp_indices=fp_indices,
            target_ratio=0.4,
            epochs=150,
            random_state=42 + idx
        )
        X_group_aug_scaled, y_group_aug = vae_augmenter.fit_resample(X_group_scaled, y_group)

        model = create_ensemble_model()
        model.fit(X_group_aug_scaled, y_group_aug)

        models.append(model)
        scalers.append(scaler)

        m_eval = evaluate_model(y_group_aug, model.predict_proba(X_group_aug_scaled)[:, 1], method=threshold_method)
        logging.info(f"      [Fold 内部验证] AUC: {m_eval['auc']:.3f}, AUPR: {m_eval['aupr']:.3f}, F1: {m_eval['f1']:.3f}")

    return models, scalers

def validate_with_3_ensembles(models, scalers, X_val, y_val, threshold_method='f1'):
    preds = []
    for model, scaler in zip(models, scalers):
        preds.append(model.predict_proba(scaler.transform(X_val))[:, 1])

    final_preds = np.mean(preds, axis=0)
    return final_preds, evaluate_model(y_val, final_preds, method=threshold_method)


def main():
    logging.info("加载数据......")
    model_suffix = os.path.basename(data_dir).replace('combined_features_', '')
    full_data, feature_names, _ = load_features(data_dir)
    full_data['pdbid'] = full_data['pocket_name'].str.split('_').str[0]

    X = full_data.drop(['pocket_name', 'label', 'pdbid'], axis=1).values
    y = full_data['label'].values.astype(int)
    groups = full_data['pdbid'].values
    pocket_names = full_data['pocket_name'].values

    logging.info("\n开始全局特征选择...")
    X_pre_scaled = StandardScaler().fit_transform(X)
    feature_mask = select_features(X_pre_scaled, y, feature_names, groups)
    X_selected = X[:, feature_mask]
    selected_features = np.array(feature_names)[feature_mask].tolist()

    plm_indices = []
    fp_indices = []
    for i, f_name in enumerate(selected_features):
        if 'fpocket' in str(f_name).lower():
            fp_indices.append(i)
        else:
            plm_indices.append(i)

    logging.info(f"  [特征拆分] PLM 嵌入特征保留: {len(plm_indices)} 维")
    logging.info(f"  [特征拆分] FPocket 物理特征保留: {len(fp_indices)} 维")

    ensemble_results, optimal_thresholds, oof_results = [], [], []
    kf = GroupKFold(n_splits=5)

    logging.info("\n===== Starting 5-Fold Cross-Validation =====")
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_selected, y, groups=groups)):
        logging.info(f"\n[{'-'*10} Fold {fold + 1}/5 {'-'*10}]")

        models, scalers = train_3_ensemble_models(
            X_selected[train_idx], y[train_idx], groups[train_idx],
            plm_indices=plm_indices, fp_indices=fp_indices,
            threshold_method=THRESHOLD_METHOD
        )

        pred, metrics = validate_with_3_ensembles(
            models, scalers, X_selected[val_idx], y[val_idx],
            threshold_method=THRESHOLD_METHOD
        )

        ensemble_results.append(metrics)
        optimal_thresholds.append(metrics['threshold'])
        oof_results.append(pd.DataFrame({'pocket_name': pocket_names[val_idx], 'Probability': pred, 'True_Label': y[val_idx], 'Fold': fold + 1}))

        logging.info(f"  >> Fold {fold + 1} 验证集结果: AUC={metrics['auc']:.4f}, AUPR={metrics['aupr']:.4f}, MCC={metrics['mcc']:.4f}")

    print_metrics_table(ensemble_results, "Latent Perturbation Enhanced Pipeline")

    results_dir = os.path.join(base_save_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    pd.concat(oof_results).to_csv(os.path.join(results_dir, f"{model_name}_oof_predictions.csv"), index=False)
    pd.DataFrame(ensemble_results).to_csv(os.path.join(results_dir, f"{model_name}_cv_results.csv"), index=False)

    logging.info("\nTraining final model on full dataset...")
    final_models, final_scalers = train_3_ensemble_models(
        X_selected, y, groups,
        plm_indices=plm_indices, fp_indices=fp_indices,
        threshold_method=THRESHOLD_METHOD
    )

    global_scaler = StandardScaler().fit(X_selected)

    joblib.dump({
        'ensemble_models': final_models,
        'ensemble_scalers': final_scalers,
        'feature_mask': feature_mask,
        'feature_names': feature_names,
        'selected_features': selected_features,
        'model_type': 'Latent_Perturbation_Enhanced',
        'mean_threshold': np.mean(optimal_thresholds),
        'threshold_method': THRESHOLD_METHOD,
        'scaler': global_scaler
    }, os.path.join(base_save_dir, f"AlloPED-pocket_Enhanced_{model_suffix}.pkl"))

    mean_metrics_dict = {
        'Acc': np.mean([r['acc'] for r in ensemble_results]),
        'Pre': np.mean([r['precision'] for r in ensemble_results]),
        'Recall': np.mean([r['recall'] for r in ensemble_results]),
        'Spe': np.mean([r['specificity'] for r in ensemble_results]),
        'MCC': np.mean([r['mcc'] for r in ensemble_results]),
        'AUC': np.mean([r['auc'] for r in ensemble_results]),
        'AUPR': np.mean([r['aupr'] for r in ensemble_results]),
        'F1': np.mean([r['f1'] for r in ensemble_results])
    }

    mean_metrics_df = pd.DataFrame([mean_metrics_dict])
    mean_metrics_df.to_csv(os.path.join(results_dir, f"{model_name}_mean_metrics.csv"), index=False)

    with open(os.path.join(results_dir, f"{model_name}.txt"), 'w') as f:
        f.write("Training Results (Latent Perturbation & Safe-Generation)\n")
        f.write(f"Total Features Output: {X_selected.shape[1]}\n")
        f.write(f"PLM Dimensions: {len(plm_indices)}, FPocket Dimensions: {len(fp_indices)}\n")
        f.write(f"Threshold Method Used: {THRESHOLD_METHOD}\n\n")

        target_columns = ['Acc', 'Pre', 'Recall', 'Spe', 'MCC', 'AUC', 'AUPR', 'F1']
        f.write("\t".join(target_columns) + "\n")

        formatted_values = [f"{mean_metrics_dict[col]:.4f}" for col in target_columns]
        f.write("\t".join(formatted_values) + "\n")

    logging.info("\nAll files and models saved successfully!")
    logging.info(f"Log saved at: {log_file}")

if __name__ == "__main__":
    main()
