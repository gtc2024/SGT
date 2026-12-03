import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import ndcg_score
from xgboost import XGBRanker, XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import permutation_importance
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# --- 1. 全局绘图美化设置 ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid", context="paper")

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.weight': 'bold',
    'axes.labelweight': 'bold',
    'axes.titleweight': 'bold',
    'figure.titleweight': 'bold',
    'axes.unicode_minus': False,
    'font.size': 16,
    'axes.titlesize': 22,
    'axes.labelsize': 18,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14
})

script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
os.chdir(script_dir)
output_dir = os.path.join(script_dir, 'output_model_full_stats_v3')
os.makedirs(output_dir, exist_ok=True)


# ==========================================
# 2. 数据处理逻辑
# ==========================================
def load_data(directory):
    dataframes = []
    directory = str(directory)
    if not os.path.exists(directory):
        raise FileNotFoundError(f"目录不存在: {directory}")

    for folder in os.listdir(directory):
        folder_path = os.path.join(directory, folder)
        if os.path.isdir(folder_path):
            for file in os.listdir(folder_path):
                if file.endswith(('.csv', '.xlsx')) and file.startswith(str(folder)):
                    file_path = os.path.join(folder_path, file)
                    try:
                        df = pd.read_csv(file_path, encoding='utf-8') if file.endswith('.csv') else pd.read_excel(
                            file_path)
                        df['Material'] = str(folder)
                        df.columns = df.columns.astype(str).str.strip()
                        column_mapping = {'Effecitiveness': 'Effectiveness', '化合物名称': 'Name', 'Components': 'Name',
                                          'Q marker': 'Q-marker'}
                        df = df.rename(columns=column_mapping)
                        if 'Q-marker' not in df.columns: df['Q-marker'] = 0
                        df['Q-marker'] = pd.to_numeric(df['Q-marker'], errors='coerce').fillna(0)
                        dataframes.append(df)
                    except Exception as e:
                        print(f"读取文件 {file} 出错: {e}")
    if not dataframes: raise ValueError(f"未能在路径 {directory} 下找到有效数据。")
    return pd.concat(dataframes, ignore_index=True)


def preprocess_data(df, is_training=True):
    # 统一列名处理
    name_cols = [col for col in df.columns if any(x in col for x in ['Name', 'Component', 'Compound', '化合物'])]
    df['Name'] = df[name_cols].bfill(axis=1).ffill(axis=1).iloc[:, 0].astype(str) if name_cols else "Unknown"

    base_features = ['Traceability', 'Effectiveness', 'Measurability', 'Compatibility', 'Specificity']
    for k in base_features:
        cols = [c for c in df.columns if k.lower() in str(c).lower()]
        if cols:
            temp_df = df[cols].apply(pd.to_numeric, errors='coerce')
            df[k] = temp_df.mean(axis=1).fillna(0)
        else:
            df[k] = 0.0

    if 'Material' not in df.columns:
        df['Material'] = 'Unknown_Material'

    # 归一化处理
    scaler = StandardScaler()
    for mat, group in df.groupby('Material'):
        if len(group) > 1:
            df.loc[group.index, base_features] = scaler.fit_transform(group[base_features])
        else:
            df.loc[group.index, base_features] = 0.0

    # 特征工程 (Interaction Features)
    epsilon = 1e-6
    df['Eff_x_Tra'] = df['Effectiveness'] * df['Traceability']
    df['Eff_x_Spe'] = df['Effectiveness'] * df['Specificity']
    df['Spe_x_Mea'] = df['Specificity'] * df['Measurability']
    df['Tra_x_Mea'] = df['Traceability'] * df['Measurability']
    df['Eff_x_Com'] = df['Effectiveness'] * df['Compatibility']
    df['Tra_x_Spe'] = df['Traceability'] * df['Specificity']
    df['Mea_x_Com'] = df['Measurability'] * df['Compatibility']
    df['Spe_x_Com'] = df['Specificity'] * df['Compatibility']
    df['Eff_x_Mea'] = df['Effectiveness'] * df['Measurability']
    df['Tra_x_Com'] = df['Traceability'] * df['Compatibility']
    df['Golden_Triangle'] = df['Effectiveness'] * df['Traceability'] * df['Specificity']
    df['Eff_sq'] = df['Effectiveness'] ** 2
    df['Tra_sq'] = df['Traceability'] ** 2
    df['Spe_sq'] = df['Specificity'] ** 2
    df['Key_Sum'] = df[base_features].sum(axis=1)
    df['Key_Mean'] = df[base_features].mean(axis=1)
    df['Key_Std'] = df[base_features].std(axis=1).fillna(0)
    df['Harmonic_Impact'] = 5.0 / (1.0 / (df[base_features].abs() + 0.5).sum(axis=1))
    df['Dist_to_Perfect'] = np.sqrt(((df[base_features] - 1.5) ** 2).sum(axis=1))
    df['Eff_Efficiency'] = df['Effectiveness'] / (df['Measurability'].abs() + epsilon)

    final_features = base_features + ['Eff_x_Tra', 'Eff_x_Spe', 'Spe_x_Mea', 'Tra_x_Mea', 'Eff_x_Com', 'Tra_x_Spe',
                                      'Mea_x_Com', 'Spe_x_Com', 'Eff_x_Mea', 'Tra_x_Com', 'Golden_Triangle', 'Eff_sq',
                                      'Tra_sq', 'Spe_sq', 'Key_Sum', 'Key_Mean', 'Key_Std', 'Harmonic_Impact',
                                      'Dist_to_Perfect', 'Eff_Efficiency']

    X = df[final_features].replace([np.inf, -np.inf], 0).fillna(0)
    y = df['Q-marker'] if 'Q-marker' in df.columns else pd.Series([0] * len(df))
    return X, y, df['Material'], df['Name'], final_features


# ==========================================
# 3. 评估指标
# ==========================================
def average_precision(true_labels, scores, k=5):
    order = np.argsort(-np.array(scores))
    relevant = np.isin(order[:k], np.where(np.array(true_labels) == 1)[0])
    precisions = [np.mean(relevant[:i + 1]) for i, rel in enumerate(relevant) if rel]
    return np.mean(precisions) if precisions else 0


def recall_at_k(true_labels, scores, k=5):
    true_indices = np.where(np.array(true_labels) == 1)[0]
    if len(true_indices) == 0: return 0
    top_k = np.argsort(-np.array(scores))[:k]
    return len(set(top_k) & set(true_indices)) / min(k, len(true_indices))


class SimpleRankNet:
    def __init__(self): self.model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)

    def fit(self, X, y): self.model.fit(X, y)

    def predict_proba(self, X): return self.model.predict_proba(X)

    def predict(self, X): return self.model.predict_proba(X)[:, 1]


# ==========================================
# 4. 训练与全局数据收集
# ==========================================
def train_and_evaluate(X, y, groups, names, feature_names):
    gkf = GroupKFold(n_splits=min(8, len(groups.unique())))
    fold_results = []
    global_shap_storage, global_X_storage, global_y_storage = [], [], []
    global_groups_storage, global_names_storage = [], []
    last_lambdamart_model = None

    models = {
        'LambdaMART': XGBRanker(objective='rank:ndcg', eval_metric='ndcg@5', learning_rate=0.03, max_depth=6,
                                n_estimators=500, subsample=0.8, colsample_bytree=0.8, random_state=42),
        'XGBoost': XGBClassifier(eval_metric='logloss', random_state=42),
        'RankNet': SimpleRankNet(),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }

    print(">>> 正在进行交叉验证并收集全局 SHAP 数据...")

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        groups_train, groups_test = groups.iloc[train_idx], groups.iloc[test_idx]
        group_sizes_train = [sum(groups_train == m) for m in groups_train.unique()]

        for name, model in models.items():
            if name == 'LambdaMART':
                model.fit(X_train, y_train, group=group_sizes_train)
                explainer = shap.TreeExplainer(model)
                shap_v = explainer.shap_values(X_test)
                global_shap_storage.append(shap_v)
                global_X_storage.append(X_test)
                global_y_storage.append(y_test)
                global_groups_storage.append(groups_test)
                global_names_storage.append(names.iloc[test_idx])
                last_lambdamart_model = model
            else:
                model.fit(X_train, y_train)

            current_fold_metrics = []
            for material in groups_test.unique():
                mask = (groups_test == material)
                if np.sum(y_test[mask]) == 0: continue
                s = model.predict_proba(X_test[mask])[:, 1] if hasattr(model, "predict_proba") else model.predict(
                    X_test[mask])
                current_fold_metrics.append({
                    'NDCG@5': ndcg_score([y_test[mask]], [s], k=5),
                    'MAP@5': average_precision(y_test[mask], s, k=5),
                    'Recall@5': recall_at_k(y_test[mask], s, k=5)
                })

            if current_fold_metrics:
                fold_avg = pd.DataFrame(current_fold_metrics).mean()
                fold_results.append(
                    {'Fold': fold, 'Model': name, 'NDCG@5': fold_avg['NDCG@5'], 'MAP@5': fold_avg['MAP@5'],
                     'Recall@5': fold_avg['Recall@5']})

    # 保存模型
    joblib.dump(last_lambdamart_model, os.path.join(output_dir, 'best_qmarker_model.pkl'))

    df_folds = pd.DataFrame(fold_results)
    summary_display = df_folds.groupby('Model')[['NDCG@5', 'MAP@5', 'Recall@5']].agg(['mean', 'std'])
    print("\n性能汇总 (Mean ± SD):\n", summary_display)

    return {
        'all_shap': np.vstack(global_shap_storage),
        'all_X': pd.concat(global_X_storage),
        'all_y': pd.concat(global_y_storage),
        'all_groups': pd.concat(global_groups_storage),
        'all_names': pd.concat(global_names_storage),
        'last_model': last_lambdamart_model
    }


# ==========================================
# 5. 全局深度解释 (L1-L4)
# ==========================================
def explain_best_model_hierarchical(objs, feature_names, output_dir):
    print("\n>>> 正在生成解释图表...")
    X_global, y_global, shap_global = objs['all_X'], objs['all_y'], objs['all_shap']
    groups_global, names_global, model = objs['all_groups'], objs['all_names'], objs['last_model']
    bold_font = {'family': 'serif', 'weight': 'bold', 'size': 22}
    label_font = {'family': 'serif', 'weight': 'bold', 'size': 18}

    # L1: Permutation Importance
    perm = permutation_importance(model, X_global, y_global, n_repeats=5, random_state=42)
    df_perm = pd.DataFrame({'Feature': feature_names, 'Importance': perm.importances_mean}).sort_values('Importance',
                                                                                                        ascending=False)
    plt.figure(figsize=(14, 12))
    sns.barplot(data=df_perm.head(15), y='Feature', x='Importance', palette='magma')
    plt.title('L1: Global Importance (Total Dataset)', fontdict=bold_font)
    plt.xlabel('Importance Score', fontdict=label_font);
    plt.ylabel('Features', fontdict=label_font)
    plt.tight_layout();
    plt.savefig(os.path.join(output_dir, 'L1_Global_Importance.png'), dpi=300);
    plt.close()

    # L2: SHAP Summary
    plt.figure(figsize=(16, 12))
    shap.summary_plot(shap_global, X_global, feature_names=feature_names, show=False, cmap='coolwarm')
    plt.title('L2: Global SHAP Summary', fontdict=bold_font, pad=30)
    plt.tight_layout();
    plt.savefig(os.path.join(output_dir, 'L2_Global_SHAP_Summary.png'), dpi=300);
    plt.close()

    # L3: Heatmap
    shap_df = pd.DataFrame(shap_global, columns=feature_names)
    shap_df['Material'] = groups_global.values
    group_shap = shap_df.groupby('Material')[feature_names].apply(lambda x: x.abs().mean())
    plt.figure(figsize=(22, 14))
    ax3 = sns.heatmap(group_shap, annot=False, cmap='YlGnBu', cbar_kws={'label': 'Mean |SHAP Value|'})
    plt.title('L3: Material-wise Feature Heatmap', fontdict=bold_font)
    plt.xticks(rotation=45, ha='right', weight='bold', size=14);
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'L3_Groupwise_Heatmap.png'), dpi=300);
    plt.close()

    # L4: Waterfall
    scores = model.predict(X_global)
    idx = np.argmax(scores)
    explainer = shap.TreeExplainer(model)
    base_value = explainer.expected_value[0] if isinstance(explainer.expected_value,
                                                           (list, np.ndarray)) else explainer.expected_value
    plt.figure(figsize=(16, 10))
    shap.plots._waterfall.waterfall_legacy(base_value, shap_global[idx], feature_names=feature_names, show=False)
    plt.title(f'L4: Global Top Case - {names_global.iloc[idx]}', fontdict=bold_font)
    plt.tight_layout();
    plt.savefig(os.path.join(output_dir, 'L4_Waterfall_Case.png'), dpi=300, bbox_inches='tight');
    plt.close()


# ==========================================
# 6. 实际样本预测功能
# ==========================================
def run_application_prediction(model, application_dir, output_dir):
    print(f"\n>>> 正在进行实际样本预测: {application_dir}")
    if not os.path.exists(application_dir):
        print(f"跳过预测：找不到路径 {application_dir}")
        return

    app_files = [f for f in os.listdir(application_dir) if f.endswith(('.csv', '.xlsx'))]
    all_results = []

    for file in app_files:
        path = os.path.join(application_dir, file)
        df_app = pd.read_csv(path) if file.endswith('.csv') else pd.read_excel(path)

        # 使用相同的特征工程逻辑
        X_app, _, _, names_app, _ = preprocess_data(df_app, is_training=False)

        # 预测得分
        scores = model.predict(X_app)

        res_df = pd.DataFrame({
            'Compound_Name': names_app,
            'Prediction_Score': scores,
            'Source_File': file
        })
        res_df = res_df.sort_values(by='Prediction_Score', ascending=False).reset_index(drop=True)
        res_df['Rank'] = res_df.index + 1
        all_results.append(res_df)

    if all_results:
        final_df = pd.concat(all_results)
        final_df.to_csv(os.path.join(output_dir, 'Q_marker_Rank_Results.csv'), index=False, encoding='utf-8-sig')
        print(f">>> 预测结果已保存。Top 5 样本：\n{final_df.head(5)}")


# ==========================================
# 7. 主程序入口
# ==========================================
if __name__ == '__main__':
    # 路径配置
    data_path = r'D:\桌面-2022\XYHJ-Manuscript-20250228\Q_marker'
    app_path = r'D:\桌面-2022\XYHJ-Manuscript-20250228\application'

    try:
        # 1. 加载与训练
        raw_df = load_data(data_path)
        X, y, groups, names, f_names = preprocess_data(raw_df)
        explanation_objs = train_and_evaluate(X, y, groups, names, f_names)

        # 2. 深度解释
        explain_best_model_hierarchical(explanation_objs, f_names, output_dir)

        # 3. 实际应用预测
        run_application_prediction(explanation_objs['last_model'], app_path, output_dir)

        print(f"\n所有任务已完成！输出目录: {output_dir}")

    except Exception as e:
        import traceback;

        traceback.print_exc()