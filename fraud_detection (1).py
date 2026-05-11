# =============================================================
# DETECTIE FRAUDE PE TRANZACTII BANCARE — VERSIUNEA FINALA
# Dataset: fraudTrain.csv (2019) + fraudTest.csv (2020)
#
# Aceasta versiune combina:
#   → Simplitatea si comentariile clare din versiunea 2
#   → Fix-urile tehnice corecte din versiunea 1:
#
#   FIX 1 — OneHotEncoder pe 'category' (nu LabelEncoder)
#            LabelEncoder impunea o ordine falsa (grocery=3 > gas=2)
#            care distorsiona modelele liniare si MLP.
#
#   FIX 2 — clip(18, 100) pe setul de test (nu between/filtrare)
#            between() stergea randuri din test si schimba
#            denominatorul metricilor → rezultate false.
#
#   FIX 3 — Class weights MLP = [1.0, 1.0] (doar undersampling)
#            Undersampling-ul 10:1 face deja treaba de balansare.
#            Daca am calcula greutati peste undersampling, am aplica
#            doua corectii cumulate → frauda ponderata ~100x fata de
#            prevalenta naturala → probabilitati sistematic prea mari
#            (Brier/LogLoss umflate).
#
#   FIX 4 — self.train() in loc de super().train() in FraudMLP.fit()
#            super().train() este fragil si non-standard PyTorch.
#
#   FIX 5 — Indicii dupa reset_index gestionati corect la undersampling
#            Evitam coliziunea de indici intre setul de validare si train.
#
#   FIX 6 — scaler.fit() pe X_cls_raw (train inainte de undersampling,
#            dar fara validare). Astfel statisticile scaler-ului reflecta
#            distributia naturala (~0.5% fraude), care se potriveste cu
#            distributia de inferenta de pe test, nu amestecul artificial
#            10:1 din X_train. Zero data leakage din validare.
#
#   ELIMINAT — dist_km scos din features
#            Analiza importantei variabilelor (Random Forest + Decision Tree)
#            a aratat contributie neglijabila, confirmand ca coordonatele
#            merchantilor din dataset sunt sintetice, nu reale.
# =============================================================

# ── Biblioteci necesare ──────────────────────────────────────
import pathlib
import warnings

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# =============================================================
# SECTIUNEA 0: CONFIGURARE
# =============================================================

CALE_TRAIN  = pathlib.Path(r"C:\Users\Asus\Desktop\fraudTrain.csv")
CALE_TEST   = pathlib.Path(r"C:\Users\Asus\Desktop\fraudTest.csv")
DIR_IESIRE = pathlib.Path(r"C:\Users\Asus\Desktop\LICENTA_DOC")

SEED        = 42
RATIO_UNDER = 10
VAL_SIZE    = 0.20

BATCH_SIZE  = 512
N_EPOCI     = 50
PATIENCE    = 10

DIR_IESIRE.mkdir(parents=True, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

dl_generator = torch.Generator()
dl_generator.manual_seed(SEED)

def cale(nume_fisier):
    return str(DIR_IESIRE / nume_fisier)


# =============================================================
# SECTIUNEA 1: FUNCTII UTILITARE
# =============================================================

def salveaza_grafic(fig, nume_fisier):
    fig.tight_layout()
    fig.savefig(cale(nume_fisier), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [Salvat: {nume_fisier}]")


def calculeaza_metrici(y_true, y_prob, prag=0.5):
    y_pred         = (y_prob >= prag).astype(int)
    report         = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    cm             = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrici = {
        "Accuracy" : round(report['accuracy'],                       4),
        "Precision": round(report['1']['precision'],                 4),
        "Recall"   : round(report['1']['recall'],                    4),
        "F1-Score" : round(report['1']['f1-score'],                  4),
        "AUC-ROC"  : round(roc_auc_score(y_true, y_prob),           4),
        "AUC-PR"   : round(average_precision_score(y_true, y_prob),  4),
        "FNR"      : round(fn / (fn + tp) if (fn + tp) > 0 else 0,  4),
        "FPR"      : round(fp / (fp + tn) if (fp + tn) > 0 else 0,  4),
        "Brier"    : round(brier_score_loss(y_true, y_prob),         4),
        "LogLoss"  : round(log_loss(y_true, y_prob),                 4),
    }

    artefacte = {"cm": cm, "y_prob": y_prob, "y_pred": y_pred}
    return metrici, artefacte


def preproceseaza_train(df):
    df = df.copy()

    df['dob']                   = pd.to_datetime(df['dob'])
    df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])

    df['varsta'] = ((df['trans_date_trans_time'] - df['dob']).dt.days / 365.25).astype(int)

    n_inainte = len(df)
    df = df[df['varsta'].between(18, 100)].copy()
    n_eliminat = n_inainte - len(df)
    if n_eliminat > 0:
        print(f"  [train] Eliminate {n_eliminat:,} randuri cu varsta imposibila")

    df['ora']  = df['trans_date_trans_time'].dt.hour
    df['luna'] = df['trans_date_trans_time'].dt.month

    # amt_log — transformat logaritmic pentru distributie mai uniforma
    df['amt_log'] = np.log1p(df['amt'])


    df = df.rename(columns={'is_fraud': 'isFraud'})

    cols_necesare = [
        'amt', 'amt_log', 'category', 'gender', 'city_pop',
        'lat', 'long', 'merch_lat', 'merch_long',
        'varsta', 'ora', 'luna', 'isFraud'
    ]

    n_inainte = len(df)
    df = df[cols_necesare].dropna()
    if n_inainte - len(df) > 0:
        print(f"  [train dropna] Eliminate {n_inainte - len(df):,} randuri cu valori lipsa")

    return df


def preproceseaza_test(df):
    """
    FIX 2: Folosim clip() in loc de between()/filtrare pe varste.
    between() sterge randuri din test si schimba denominatorul metricilor
    → rezultate false. clip() corecteaza fara sa stearga niciun rand.
    """
    df = df.copy()

    df['dob']                   = pd.to_datetime(df['dob'])
    df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])

    df['varsta'] = ((df['trans_date_trans_time'] - df['dob']).dt.days / 365.25).astype(int)

    n_clip = ((df['varsta'] < 18) | (df['varsta'] > 100)).sum()
    df['varsta'] = df['varsta'].clip(18, 100)
    if n_clip > 0:
        print(f"  [test] {n_clip:,} varste aberante corectate prin clip(18, 100)")

    df['ora']  = df['trans_date_trans_time'].dt.hour
    df['luna'] = df['trans_date_trans_time'].dt.month

    df['amt_log'] = np.log1p(df['amt'])

    # dist_km ELIMINAT

    df = df.rename(columns={'is_fraud': 'isFraud'})

    cols_necesare = [
        'amt', 'amt_log', 'category', 'gender', 'city_pop',
        'lat', 'long', 'merch_lat', 'merch_long',
        'varsta', 'ora', 'luna', 'isFraud'
    ]

    n_inainte = len(df)
    df = df[cols_necesare].dropna()
    if n_inainte - len(df) > 0:
        print(f"  [test dropna] Eliminate {n_inainte - len(df):,} randuri cu valori lipsa")

    return df


# =============================================================
# SECTIUNEA 2: INCARCARE DATE
# =============================================================
print("=" * 60)
print("SECTIUNEA 2: Incarcare date")
print("=" * 60)

train_raw = pd.read_csv(CALE_TRAIN)
test_raw  = pd.read_csv(CALE_TEST)

print(f"Train (2019): {len(train_raw):,} randuri | "
      f"Fraude: {train_raw['is_fraud'].sum():,} ({train_raw['is_fraud'].mean()*100:.3f}%)")
print(f"Test  (2020): {len(test_raw):,} randuri  | "
      f"Fraude: {test_raw['is_fraud'].sum():,} ({test_raw['is_fraud'].mean()*100:.3f}%)")


# =============================================================
# SECTIUNEA 3: PREPROCESARE + ENCODARE
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 3: Preprocesare + Encodare")
print("=" * 60)

train_df = preproceseaza_train(train_raw)
test_df  = preproceseaza_test(test_raw)

# Gender: LabelEncoder (doar 2 valori F/M)
le_gender = LabelEncoder()
le_gender.fit(train_df['gender'])
train_df['gender_enc'] = le_gender.transform(train_df['gender'])
test_df['gender_enc']  = le_gender.transform(test_df['gender'])

# FIX 1: Category: OneHotEncoder (nu LabelEncoder)
ohe_category = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
ohe_category.fit(train_df[['category']])
cat_cols = [f"cat_{c}" for c in ohe_category.categories_[0]]

train_cat = pd.DataFrame(
    ohe_category.transform(train_df[['category']]),
    columns=cat_cols, index=train_df.index)
test_cat = pd.DataFrame(
    ohe_category.transform(test_df[['category']]),
    columns=cat_cols, index=test_df.index)

train_df = pd.concat([train_df, train_cat], axis=1)
test_df  = pd.concat([test_df,  test_cat],  axis=1)

joblib.dump(le_gender,    cale('le_gender.pkl'))
joblib.dump(ohe_category, cale('ohe_category.pkl'))

print(f"Gender   : {list(le_gender.classes_)} → 0/1")
print(f"Categorii: {list(ohe_category.categories_[0])}")
print(f"  → {len(cat_cols)} coloane one-hot create")

# Features
FEATURES_NUMERICE = [
    'amt',
    'amt_log',
    'gender_enc',
    'city_pop',
    'lat', 'long',
    'merch_lat', 'merch_long',
    'varsta',
    'ora',
    'luna',
]
FEATURES = FEATURES_NUMERICE + cat_cols

X_train_full = train_df[FEATURES].reset_index(drop=True)
y_train_full = train_df['isFraud'].reset_index(drop=True)
X_test       = test_df[FEATURES].reset_index(drop=True)
y_test       = test_df['isFraud'].reset_index(drop=True)

print(f"\nTotal features: {len(FEATURES)} "
      f"({len(FEATURES_NUMERICE)} numerice + {len(cat_cols)} one-hot)")
print(f"\nDate inainte de undersampling:")
print(f"  Train: {len(X_train_full):,} | Fraude: {y_train_full.sum():,} "
      f"({y_train_full.mean()*100:.2f}%)")
print(f"  Test : {len(X_test):,} | Fraude: {y_test.sum():,} "
      f"({y_test.mean()*100:.2f}%)")


# =============================================================
# SECTIUNEA 4: UNDERSAMPLING + SPLIT VALIDARE
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 4: Undersampling + Split validare")
print("=" * 60)

rng             = np.random.default_rng(SEED)
n_total         = len(X_train_full)

idx_fraude_tot  = np.where(y_train_full.values == 1)[0]
idx_normale_tot = np.where(y_train_full.values == 0)[0]

n_val_fraude  = int(len(idx_fraude_tot)  * VAL_SIZE)
n_val_normale = int(len(idx_normale_tot) * VAL_SIZE)

if n_val_fraude == 0:
    raise ValueError("Prea putine fraude pentru split validare. Micsoreaza VAL_SIZE.")

idx_val_fraude  = rng.choice(idx_fraude_tot,  n_val_fraude,  replace=False)
idx_val_normale = rng.choice(idx_normale_tot, n_val_normale, replace=False)
idx_val         = np.concatenate([idx_val_fraude, idx_val_normale])

idx_cls = np.setdiff1d(np.arange(n_total), idx_val)

X_val = X_train_full.iloc[idx_val].reset_index(drop=True)
y_val = y_train_full.iloc[idx_val].reset_index(drop=True)

# FIX 5: fara reset_index inainte de undersampling
X_cls_raw = X_train_full.iloc[idx_cls]
y_cls_raw = y_train_full.iloc[idx_cls]

idx_fraude_cls  = X_cls_raw.index[y_cls_raw == 1].tolist()
idx_normale_cls = X_cls_raw.index[y_cls_raw == 0].tolist()

n_normale_necesar  = min(len(idx_fraude_cls) * RATIO_UNDER, len(idx_normale_cls))
idx_normale_sample = rng.choice(idx_normale_cls, n_normale_necesar, replace=False)

idx_train_bal = np.concatenate([idx_fraude_cls, idx_normale_sample])
rng.shuffle(idx_train_bal)

X_train = X_train_full.loc[idx_train_bal].reset_index(drop=True)
y_train = y_train_full.loc[idx_train_bal].reset_index(drop=True)

raport = (y_train == 0).sum() / (y_train == 1).sum()
print(f"Dupa undersampling ({raport:.0f}:1):")
print(f"  Train bal : {len(X_train):,} | Fraude: {y_train.sum():,} ({y_train.mean()*100:.2f}%)")
print(f"  Validare  : {len(X_val):,} | Fraude: {y_val.sum():,} ({y_val.mean()*100:.2f}%) — distributie REALA")
print(f"  Test      : {len(X_test):,} | Fraude: {y_test.sum():,} ({y_test.mean()*100:.2f}%) — NEATINS")


# =============================================================
# SECTIUNEA 5: SCALARE
#
# FIX 6: fit pe X_cls_raw (train INAINTE de undersampling, fara validare).
# Astfel statisticile scaler-ului (mean, std) reflecta distributia naturala
# (~0.5% fraude), care se potriveste cu distributia de pe test.
# Daca am face fit pe X_train (dupa undersampling 10:1), statisticile
# ar fi calculate pe un amestec artificial care nu mai reprezinta realitatea.
# Validarea (X_val) NU e inclusa in fit → zero data leakage.
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 5: Scalare")
print("=" * 60)

scaler = StandardScaler()
scaler.fit(X_cls_raw[FEATURES_NUMERICE])  # doar numerice, fara cat_*

X_train_sc = pd.concat([
    pd.DataFrame(scaler.transform(X_train[FEATURES_NUMERICE]),
                 columns=FEATURES_NUMERICE),
    X_train[cat_cols].reset_index(drop=True)
], axis=1)

X_val_sc = pd.concat([
    pd.DataFrame(scaler.transform(X_val[FEATURES_NUMERICE]),
                 columns=FEATURES_NUMERICE),
    X_val[cat_cols].reset_index(drop=True)
], axis=1)

X_test_sc = pd.concat([
    pd.DataFrame(scaler.transform(X_test[FEATURES_NUMERICE]),
                 columns=FEATURES_NUMERICE),
    X_test[cat_cols].reset_index(drop=True)
], axis=1)

joblib.dump(scaler, cale('scaler.pkl'))
print(f"Scaler salvat. Mean 'amt' pe train: {scaler.mean_[0]:.2f}")


# =============================================================
# SECTIUNEA 6: EDA (Analiza Exploratorie)
# Facem EDA NUMAI pe train — nu ne uitam in test.
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 6: Analiza Exploratorie (EDA)")
print("=" * 60)

eda_df     = train_df.copy()
fraude_df  = eda_df[eda_df['isFraud'] == 1]
normale_df = eda_df[eda_df['isFraud'] == 0]

# 1. Fraude pe gen
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
gen_total  = eda_df.groupby('gender')['isFraud'].count()
gen_fraude = eda_df.groupby('gender')['isFraud'].sum()
gen_pct    = (gen_fraude / gen_total * 100).round(2)

axes[0].bar(gen_fraude.index, gen_fraude.values,
            color=['salmon', 'steelblue'], edgecolor='black')
axes[0].set_title('Numar Fraude pe Gen')
axes[0].set_xlabel('Gen')
axes[0].set_ylabel('Numar fraude')
for i, (idx, val) in enumerate(gen_fraude.items()):
    axes[0].text(i, val + 10, f'{val:,}', ha='center', fontsize=11)

axes[1].bar(gen_pct.index, gen_pct.values,
            color=['salmon', 'steelblue'], edgecolor='black')
axes[1].set_title('Rata de Frauda pe Gen (%)')
axes[1].set_xlabel('Gen')
axes[1].set_ylabel('% tranzactii frauduloase')
for i, (idx, val) in enumerate(gen_pct.items()):
    axes[1].text(i, val + 0.01, f'{val}%', ha='center', fontsize=11)

plt.suptitle('Analiza Fraude pe Gen', fontsize=14)
salveaza_grafic(fig, 'eda_gen.png')

# 2. Fraude pe categorie merchant
cat_fraude = fraude_df['category'].value_counts()
cat_total  = eda_df.groupby('category')['isFraud'].count()
cat_pct    = (fraude_df.groupby('category').size() / cat_total * 100).sort_values(ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
cat_fraude.plot(kind='barh', ax=axes[0], color='crimson', edgecolor='black')
axes[0].set_title('Numar Fraude per Categorie')
axes[0].set_xlabel('Numar fraude')
cat_pct.plot(kind='barh', ax=axes[1], color='darkorange', edgecolor='black')
axes[1].set_title('Rata Frauda per Categorie (%)')
axes[1].set_xlabel('% fraude din total tranzactii')
plt.suptitle('Analiza Fraude pe Categorie Merchant', fontsize=14)
salveaza_grafic(fig, 'eda_categorie.png')

print("\n--- FRAUDE PER CATEGORIE (numar absolut) ---")
print(cat_fraude.to_string())
print("\n--- RATA FRAUDA PER CATEGORIE (%) ---")
print(cat_pct.sort_values(ascending=False).round(3).to_string())

# 3. Distributia varstei
fig, ax = plt.subplots(figsize=(12, 5))
ax.hist(normale_df['varsta'], bins=40, alpha=0.6,
        color='steelblue', label='Normal', density=True)
ax.hist(fraude_df['varsta'],  bins=40, alpha=0.8,
        color='red', label='Frauda', density=True)
ax.set_title('Distributia Varstei: Fraude vs Normale')
ax.set_xlabel('Varsta')
ax.set_ylabel('Densitate')
ax.legend()
ax.grid(alpha=0.3)
salveaza_grafic(fig, 'eda_varsta.png')

# 4. Distributia sumei tranzactiei
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(normale_df['amt'].clip(upper=500), bins=50, alpha=0.6,
             color='steelblue', label='Normal', density=True)
axes[0].hist(fraude_df['amt'].clip(upper=500),  bins=50, alpha=0.8,
             color='red', label='Frauda', density=True)
axes[0].set_title('Distributia Sumei (max 500)')
axes[0].set_xlabel('Suma ($)')
axes[0].set_ylabel('Densitate')
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[1].boxplot(
    [normale_df['amt'].clip(upper=1000).values,
     fraude_df['amt'].clip(upper=1000).values],
    tick_labels=['Normal', 'Frauda'], patch_artist=True,
    boxprops=dict(facecolor='steelblue', alpha=0.6))
axes[1].set_title('Boxplot Suma Tranzactie (max 1000)')
axes[1].set_ylabel('Suma ($)')
axes[1].grid(alpha=0.3)
plt.suptitle('Analiza Suma Tranzactionata', fontsize=14)
salveaza_grafic(fig, 'eda_suma.png')

# 5. Fraude pe ora din zi
toate_orele = pd.RangeIndex(24)
fraude_ora  = fraude_df['ora'].value_counts().reindex(toate_orele, fill_value=0).sort_index()
normale_ora = normale_df['ora'].value_counts().reindex(toate_orele, fill_value=0).sort_index()
total_ora   = fraude_ora + normale_ora
pct_ora     = (fraude_ora / total_ora.replace(0, np.nan) * 100).fillna(0).round(3)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fraude_ora.plot(kind='bar', ax=axes[0], color='crimson', edgecolor='black')
axes[0].set_title('Numar Fraude per Ora din Zi')
axes[0].set_xlabel('Ora')
axes[0].set_ylabel('Numar fraude')
axes[0].grid(axis='y', alpha=0.3)
pct_ora.plot(kind='bar', ax=axes[1], color='darkorange', edgecolor='black')
axes[1].set_title('Rata Frauda per Ora din Zi (%)')
axes[1].set_xlabel('Ora')
axes[1].set_ylabel('% fraude')
axes[1].grid(axis='y', alpha=0.3)
plt.suptitle('Analiza Fraude pe Ora din Zi', fontsize=14)
salveaza_grafic(fig, 'eda_ora.png')
print(fraude_ora)
# 6. Harta geografica SUA
fig, ax = plt.subplots(figsize=(14, 8))
ax.scatter(normale_df['long'].sample(min(5000, len(normale_df)), random_state=SEED),
           normale_df['lat'].sample(min(5000, len(normale_df)), random_state=SEED),
           alpha=0.1, s=1, color='steelblue', label='Normal')
ax.scatter(fraude_df['long'], fraude_df['lat'],
           alpha=0.4, s=3, color='red', label='Frauda')
ax.set_title('Locatia Geografica a Fraudelor (SUA)')
ax.set_xlabel('Longitudine')
ax.set_ylabel('Latitudine')
ax.legend(markerscale=5)
ax.grid(alpha=0.3)
salveaza_grafic(fig, 'eda_harta.png')

# 7. Top 10 state cu cele mai multe fraude
top_state = train_raw[train_raw['is_fraud'] == 1]['state'].value_counts().head(10)
fig, ax = plt.subplots(figsize=(12, 5))
top_state.plot(kind='bar', ax=ax, color='steelblue', edgecolor='black')
ax.set_title('Top 10 State cu Cele Mai Multe Fraude')
ax.set_xlabel('Stat')
ax.set_ylabel('Numar fraude')
ax.tick_params(axis='x', rotation=30)
ax.grid(axis='y', alpha=0.3)
for i, val in enumerate(top_state.values):
    ax.text(i, val + 2, str(val), ha='center', fontsize=9)
salveaza_grafic(fig, 'eda_state.png')

# 8. Matricea de corelatie (fara coloanele one-hot, fara dist_km)
cols_corr = ['amt', 'amt_log', 'city_pop', 'lat', 'long',
             'merch_lat', 'merch_long', 'varsta', 'ora', 'luna', 'isFraud']
fig, ax = plt.subplots(figsize=(13, 11))
sns.heatmap(train_df[cols_corr].corr().round(2),
            annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
ax.set_title('Matricea de Corelatie intre Variabile', fontsize=14)
salveaza_grafic(fig, 'eda_corelatie.png')

# 9. Statistici descriptive
print("\n--- STATISTICI DESCRIPTIVE (train) ---")
cols_stat = ['amt', 'amt_log', 'city_pop', 'lat', 'long',
             'merch_lat', 'merch_long', 'varsta', 'ora', 'luna']
stat = train_df[cols_stat].describe().T[['mean', 'std', 'min', '25%', '50%', '75%', 'max']]
stat.columns = ['Medie', 'Std', 'Min', 'Q1', 'Mediana', 'Q3', 'Max']
print(stat.round(2).to_string())

print("\n--- DISTRIBUTIA CLASEI TINTA ---")
print(f"  Train (2019) — Normal : {(train_df['isFraud']==0).sum():>10,} ({(train_df['isFraud']==0).mean()*100:.2f}%)")
print(f"  Train (2019) — Frauda : {(train_df['isFraud']==1).sum():>10,} ({(train_df['isFraud']==1).mean()*100:.2f}%)")
print(f"  Test  (2020) — Normal : {(test_df['isFraud']==0).sum():>10,} ({(test_df['isFraud']==0).mean()*100:.2f}%)")
print(f"  Test  (2020) — Frauda : {(test_df['isFraud']==1).sum():>10,} ({(test_df['isFraud']==1).mean()*100:.2f}%)")

# Boxplot variabile principale (fara dist_km)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].boxplot(
    [normale_df['amt'].clip(upper=500).values, fraude_df['amt'].clip(upper=500).values],
    tick_labels=['Normal', 'Frauda'], patch_artist=True,
    boxprops=dict(facecolor='steelblue', alpha=0.6))
axes[0].set_title('Suma Tranzactiei (amt)')
axes[0].set_ylabel('USD (max 500)')
axes[0].grid(alpha=0.3)

axes[1].boxplot(
    [normale_df['ora'].values, fraude_df['ora'].values],
    tick_labels=['Normal', 'Frauda'], patch_artist=True,
    boxprops=dict(facecolor='lightgreen', alpha=0.6))
axes[1].set_title('Ora Tranzactiei')
axes[1].set_ylabel('Ora (0-23)')
axes[1].grid(alpha=0.3)

plt.suptitle('Statistici Descriptive: Normal vs Frauda', fontsize=14)
salveaza_grafic(fig, 'statistici_descriptive.png')
print("EDA completa!")


# =============================================================
# SECTIUNEA 7: ANTRENARE MODELE CLASICE
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 7: Antrenare Modele Clasice")
print("=" * 60)

modele = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=SEED),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8, random_state=SEED),

    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=20, n_jobs=-1, random_state=SEED),

    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=8, learning_rate=0.05,
        scale_pos_weight=1, eval_metric='aucpr',
        n_jobs=-1, random_state=SEED),
}

rezultate = {}
artefacte = {}

n_total_modele = len(modele) + 1
for i, (nume, model) in enumerate(modele.items(), 1):
    print(f"[{i}/{n_total_modele}] Antrenez: {nume} ...")
    model.fit(X_train_sc, y_train)

    y_prob = model.predict_proba(X_test_sc)[:, 1]
    rez, art = calculeaza_metrici(y_test, y_prob, prag=0.5)

    rezultate[nume]          = rez
    artefacte[nume]          = art
    artefacte[nume]["model"] = model

    joblib.dump(model, cale(f'model_{nume.replace(" ", "_")}.pkl'))

    print(f"  F1={rez['F1-Score']} | Recall={rez['Recall']} | "
          f"Precision={rez['Precision']} | AUC-ROC={rez['AUC-ROC']} | "
          f"FNR={rez['FNR']}\n")


# =============================================================
# SECTIUNEA 8: MLP (RETEA NEURONALA) CU PYTORCH
#
# Arhitectura: 3 straturi ascunse (128 -> 64 -> 32 -> 2)
# OUTPUT: 2 valori per tranzactie (prob_normal, prob_frauda)
#
# Clasa FraudMLP incapsuleaza TOTUL:
#   - mlp.fit(...)              → antrenare cu early stopping
#   - mlp.predict_proba(x)      → probabilitati [P(normal), P(frauda)]
#   - mlp(x) sau mlp.forward(x) → logiti (folosit intern la training)
#
# Early stopping CORECT:
#   - Antrenam pe X_train_sc (date dupa undersampling 10:1, ca la celelalte modele)
#   - Monitorizam AUC-PR pe X_val_sc (validare cu distributie reala)
#   - Salvam checkpoint-ul cu cel mai bun AUC-PR pe VALIDARE
#   - Testul (X_test_sc) este atins O SINGURA DATA, la final
#   → Fara data leakage
# =============================================================
print(f"[{n_total_modele}/{n_total_modele}] Antrenez: MLP Neural Network ...")

# FIX 3: Class weights = [1.0, 1.0] (greutati egale).
# Undersampling-ul 10:1 face deja treaba de balansare a claselor.
# Daca am calcula greutati DUPA undersampling (formula n_total/(2*n_clasa)),
# am aplica DOUA corectii cumulate pentru aceeasi dezechilibrare:
#   1. Undersampling 10:1
#   2. Class weights peste setul deja echilibrat
# → frauda ar fi ponderata efectiv ~100x fata de prevalenta naturala (~0.5%)
# → loss-ul ar trata frauda ca si cum ar fi 50% din date
# → probabilitatile prezise ar fi sistematic prea mari
# → Brier si LogLoss s-ar umfla nejustificat
# Solutia curata: alegem o singura mecanism. Aici alegem undersampling.
n_train_total  = len(y_train)
n_train_normal = int((y_train == 0).sum())
n_train_frauda = int((y_train == 1).sum())
w_normal = 1.0
w_frauda = 1.0
print(f"  Distributia dupa undersampling: {n_train_normal:,} normale / {n_train_frauda:,} fraude")
print(f"  Class weights: [normal={w_normal:.3f}, frauda={w_frauda:.3f}] (egale — undersampling face balansarea)")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Dispozitiv: {device}")

# Pregatire date — X_train_sc = date dupa undersampling (ca la celelalte modele)
X_tr_np = X_train_sc.values.astype(np.float32)
y_tr_np = y_train.values.astype(np.int64)
X_vl_np = X_val_sc.values.astype(np.float32)
X_te_np = X_test_sc.values.astype(np.float32)
n_feat  = X_tr_np.shape[1]


# =============================================================
# CLASA FRAUDMLP - CONTINE ARHITECTURA + LOGICA DE ANTRENARE
# =============================================================
class FraudMLP(nn.Module):
    """
    Retea neuronala pentru clasificare binara cu output de 2 probabilitati.

    Metode disponibile:
        forward(x)          → logiti [n, 2] (folosit intern la training)
        fit(...)            → antreneaza modelul cu early stopping
        predict_proba(x)    → probabilitati [P(normal), P(frauda)]

    Atribute populate dupa fit():
        istoric_loss        → lista cu loss train per epoca
        istoric_aucpr_val   → lista cu AUC-PR validare per epoca
        best_aucpr          → cel mai bun AUC-PR pe validare
    """
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),         nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32),          nn.BatchNorm1d(32),  nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 2),           # 2 output-uri: P(normal) si P(frauda)
        )
        # Atribute populate de fit()
        self.istoric_loss      = []
        self.istoric_aucpr_val = []
        self.best_aucpr        = -np.inf

    def forward(self, x):
        """Returneaza logits — folosit la training cu CrossEntropyLoss."""
        return self.net(x)

    def predict_proba(self, x):
        """
        Returneaza probabilitatile [P(normal), P(frauda)] per esantion.
        Foloseste-l la INFERENTA (validare, testare).

        Returneaza numpy array de shape (n_samples, 2). Fiecare rand sumeaza la 1.
            output[:, 0] = P(normal)
            output[:, 1] = P(frauda)
        """
        self.eval()
        with torch.no_grad():
            logits = self.net(x)
            probs  = torch.softmax(logits, dim=1)
        return probs.cpu().numpy()

    def fit(self, X_train, y_train, X_val, y_val,
            class_weights, n_epoci=50, batch_size=512,
            learning_rate=0.001, weight_decay=1e-4,
            patience=10, cale_checkpoint='best_mlp.pt',
            device='cpu', dl_generator=None):
        """
        Antreneaza modelul cu early stopping pe AUC-PR validare.

        Parametri:
            X_train, y_train  → date de antrenare (numpy arrays)
            X_val, y_val      → date de validare (numpy arrays)
            class_weights     → tensor cu greutati per clasa
            n_epoci           → numar maxim de epoci
            batch_size        → marimea batch-ului
            learning_rate     → rata de invatare initiala
            weight_decay      → regularizare L2
            patience          → cate epoci fara imbunatatire pana la oprire
            cale_checkpoint   → unde salvam cel mai bun model
            device            → 'cuda' sau 'cpu'
            dl_generator      → Generator PyTorch pentru reproducibilitate

        Modifica self.istoric_loss, self.istoric_aucpr_val, self.best_aucpr.
        """
        # Pregatim DataLoader pentru training
        dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
        loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                             num_workers=0, generator=dl_generator)

        # Trimitem datele de validare pe device
        X_val_t = torch.tensor(X_val).to(device)

        # Loss + optimizer + scheduler
        criteriu  = nn.CrossEntropyLoss(weight=class_weights.to(device))
        optimizer = torch.optim.Adam(self.parameters(),
                                     lr=learning_rate,
                                     weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=3)

        # Reset stari interne (in caz ca fit() e apelat de mai multe ori)
        self.istoric_loss      = []
        self.istoric_aucpr_val = []
        self.best_aucpr        = -np.inf
        no_imbunatatire        = 0

        print(f"  Class weights: [normal={class_weights[0].item():.3f}, "
              f"frauda={class_weights[1].item():.3f}] | device: {device}")

        for epoca in range(1, n_epoci + 1):
            # FIX 4: self.train() — metoda standard PyTorch care activeaza
            # Dropout si BatchNorm in modul de antrenare
            self.train()
            loss_total = 0.0
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                optimizer.zero_grad()
                pierdere = criteriu(self(xb), yb)   # self(xb) = forward = logiti
                pierdere.backward()
                optimizer.step()
                loss_total += pierdere.item()

            loss_medie = loss_total / len(loader)
            self.istoric_loss.append(loss_medie)

            # Evaluare pe VALIDARE (distributie reala, neatinsa)
            y_prob_val_two = self.predict_proba(X_val_t)
            y_prob_val     = y_prob_val_two[:, 1]
            aucpr_val      = average_precision_score(y_val, y_prob_val)
            self.istoric_aucpr_val.append(aucpr_val)
            scheduler.step(aucpr_val)

            lr_curent = optimizer.param_groups[0]['lr']
            print(f"  Epoca {epoca:2d}/{n_epoci} | "
                  f"Loss train: {loss_medie:.4f} | "
                  f"AUC-PR val: {aucpr_val:.4f} | "
                  f"LR: {lr_curent:.6f}")

            # Salvam checkpoint daca s-a imbunatatit
            if aucpr_val > self.best_aucpr + 0.001:
                self.best_aucpr = aucpr_val
                no_imbunatatire = 0
                torch.save(self.state_dict(), cale_checkpoint)
                print(f"  → Cel mai bun AUC-PR val: {self.best_aucpr:.4f} "
                      f"(checkpoint salvat)")
            else:
                no_imbunatatire += 1
                if no_imbunatatire >= patience:
                    print(f"  Early stopping la epoca {epoca} "
                          f"(cel mai bun AUC-PR val: {self.best_aucpr:.4f})")
                    break

        # Incarcam cel mai bun checkpoint la final
        if pathlib.Path(cale_checkpoint).exists():
            self.load_state_dict(torch.load(cale_checkpoint,
                                            weights_only=True,
                                            map_location=device))
            print("  [Incarcat: best_mlp.pt]")
        else:
            print("  [ATENTIE] Checkpoint negasit — folosim ultimele ponderi")


# =============================================================
# UTILIZARE
# =============================================================

# 1. Cream modelul
mlp = FraudMLP(n_feat).to(device)

# 2. Pregatim class weights
class_weights = torch.tensor([w_normal, w_frauda], dtype=torch.float32)

# 3. Antrenam
mlp.fit(
    X_train=X_tr_np,
    y_train=y_tr_np,
    X_val=X_vl_np,
    y_val=y_val.values,
    class_weights=class_weights,
    n_epoci=N_EPOCI,
    batch_size=BATCH_SIZE,
    patience=PATIENCE,
    cale_checkpoint=cale('best_mlp.pt'),
    device=device,
    dl_generator=dl_generator,
)

# 4. Evaluare finala pe TEST — O SINGURA DATA
X_te_t     = torch.tensor(X_te_np).to(device)
y_prob_two = mlp.predict_proba(X_te_t)
# y_prob_two are shape (n_test, 2):
#   y_prob_two[i, 0] = P(normal)
#   y_prob_two[i, 1] = P(frauda)
#   y_prob_two[i, 0] + y_prob_two[i, 1] = 1.0 mereu

# Verificare ca probabilitatile sumeaza la 1
print(f"\n  Verificare probabilitati (primele 3 tranzactii):")
for i in range(3):
    p0, p1 = y_prob_two[i]
    print(f"    Tranzactia {i}: P(normal)={p0:.4f}, P(frauda)={p1:.4f}, "
          f"suma={p0+p1:.4f}")

# Calculam metricile — folosim coloana cu probabilitatea de frauda
# calculeaza_metrici aplica pragul intern pentru metricile binare
# si foloseste probabilitatile pentru metricile continue (AUC-ROC, AUC-PR)
y_prob_mlp = y_prob_two[:, 1]

rez_mlp, art_mlp                  = calculeaza_metrici(y_test, y_prob_mlp, prag=0.5)
rezultate["MLP (Neural Network)"] = rez_mlp
artefacte["MLP (Neural Network)"] = art_mlp
artefacte["MLP (Neural Network)"]["model"]      = mlp
artefacte["MLP (Neural Network)"]["y_prob_two"] = y_prob_two
artefacte["MLP (Neural Network)"]["y_prob"]     = y_prob_mlp

torch.save(mlp.state_dict(), cale('model_MLP.pt'))

print(f"\n  F1={rez_mlp['F1-Score']} | Recall={rez_mlp['Recall']} | "
      f"Precision={rez_mlp['Precision']} | AUC-ROC={rez_mlp['AUC-ROC']} | "
      f"FNR={rez_mlp['FNR']}")


# =============================================================
# SECTIUNEA 9: TABEL COMPARATIV
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 9: Comparatie Modele")
print("=" * 60)

df_rez = pd.DataFrame(rezultate).T
print("\n--- METRICI PERFORMANTA ---")
print(df_rez[["Accuracy", "Precision", "Recall",
              "F1-Score", "AUC-ROC", "AUC-PR"]].to_string())
print("\n--- METRICI EROARE (mai mic = mai bine) ---")
print(df_rez[["FNR", "FPR", "Brier", "LogLoss"]].to_string())

# df_rez.to_csv(cale('comparatie_modele.csv'))
# print("\n[Salvat: comparatie_modele.csv]")


# =============================================================
# SECTIUNEA 9B: ANALIZA PRAGURILOR DE DECIZIE
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 9B: Analiza Pragurilor de Decizie (0.1 / 0.5 / 0.9)")
print("=" * 60)

PRAGURI = [0.1, 0.5, 0.9]
rows = []
for nume, art in artefacte.items():
    y_prob = art['y_prob']
    for prag in PRAGURI:
        rez_prag, _ = calculeaza_metrici(y_test, y_prob, prag=prag)
        rows.append({
            "Model"    : nume,
            "Prag"     : prag,
            "Precision": rez_prag['Precision'],
            "Recall"   : rez_prag['Recall'],
            "F1-Score" : rez_prag['F1-Score'],
            "FNR"      : rez_prag['FNR'],
            "FPR"      : rez_prag['FPR'],
        })

df_praguri = pd.DataFrame(rows)

for prag in PRAGURI:
    print(f"\nPrag {prag}:")
    print(df_praguri[df_praguri['Prag'] == prag][
        ['Model', 'Precision', 'Recall', 'F1-Score', 'FNR', 'FPR']].to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
metrici_plot   = ['Recall', 'Precision', 'F1-Score']
culori_praguri = {0.1: 'steelblue', 0.5: 'darkorange', 0.9: 'crimson'}

for idx, metrica in enumerate(metrici_plot):
    for prag, culoare in culori_praguri.items():
        subset = df_praguri[df_praguri['Prag'] == prag]
        axes[idx].bar(
            [x + list(culori_praguri.keys()).index(prag) * 0.25
             for x in range(len(subset))],
            subset[metrica].values,
            width=0.25, label=f'Prag {prag}',
            color=culoare, alpha=0.8, edgecolor='black')
    axes[idx].set_title(f'{metrica} per Model si Prag', fontsize=11)
    axes[idx].set_ylabel(metrica)
    axes[idx].set_xticks([x + 0.25 for x in range(len(subset))])
    axes[idx].set_xticklabels(subset['Model'].values, rotation=15, ha='right', fontsize=8)
    axes[idx].set_ylim(0, 1.15)
    axes[idx].legend(fontsize=8)
    axes[idx].grid(axis='y', alpha=0.3)

plt.suptitle('Impactul Pragului de Decizie asupra Metricilor (0.1 / 0.5 / 0.9)', fontsize=13)
salveaza_grafic(fig, 'comparatie_praguri.png')


# =============================================================
# SECTIUNEA 10: GRAFICE COMPARATIVE
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 10: Grafice")
print("=" * 60)

# 1. Metrici principale
df_plot = df_rez[["Precision", "Recall", "F1-Score", "AUC-ROC"]].astype(float)
fig, ax = plt.subplots(figsize=(14, 6))
df_plot.plot(kind='bar', ax=ax, colormap='tab10', edgecolor='black', width=0.72)
ax.set_title('Comparatie Metrici Performanta (Prag 0.5)', fontsize=14)
ax.set_ylabel('Valoare')
ax.tick_params(axis='x', rotation=20)
ax.set_ylim(0, 1.18)
ax.legend(loc='upper right')
ax.grid(axis='y', alpha=0.3)
for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', fontsize=7, padding=2)
salveaza_grafic(fig, 'comparatie_metrici.png')

# 2. Metrici eroare
df_err = df_rez[["FNR", "FPR", "Brier"]].astype(float)
fig, ax = plt.subplots(figsize=(14, 6))
df_err.plot(kind='bar', ax=ax, colormap='Set1', edgecolor='black', width=0.72)
ax.set_title('Comparatie Metrici Eroare (mai mic = mai bine)', fontsize=14)
ax.set_ylabel('Valoare')
ax.tick_params(axis='x', rotation=20)
ax.set_ylim(0, df_err.max().max() * 1.25)
ax.legend(loc='upper right')
ax.grid(axis='y', alpha=0.3)
for container in ax.containers:
    ax.bar_label(container, fmt='%.4f', fontsize=7, padding=2)
salveaza_grafic(fig, 'comparatie_erori.png')

# 3. Matrici de confuzie
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes   = axes.flatten()
culori = ['Blues', 'Greens', 'Oranges', 'Reds', 'Purples']
for idx, (nume, rez) in enumerate(rezultate.items()):
    cm_model = artefacte[nume]['cm']
    if cm_model.size == 4:
        tn, fp, fn, tp = cm_model.ravel()
        titlu_extra = f'TP={tp:,} | FP={fp:,} | FN={fn:,} | TN={tn:,}'
    else:
        titlu_extra = '(o clasa lipsa din predictii)'
    sns.heatmap(cm_model, annot=True, fmt='d', cmap=culori[idx], ax=axes[idx],
                xticklabels=['Normal', 'Frauda'],
                yticklabels=['Normal', 'Frauda'])
    axes[idx].set_title(f'{nume}\n{titlu_extra}', fontsize=9)
    axes[idx].set_xlabel('Prezis')
    axes[idx].set_ylabel('Real')
axes[-1].set_visible(False)
plt.suptitle('Matrici de Confuzie (Prag 0.5)', fontsize=14)
salveaza_grafic(fig, 'matrici_confuzie.png')

# 4. Curbe ROC
fig, ax = plt.subplots(figsize=(10, 7))
for nume, rez in rezultate.items():
    RocCurveDisplay.from_predictions(
        y_test, artefacte[nume]['y_prob'],
        name=f"{nume} (AUC={rez['AUC-ROC']})", ax=ax)
ax.plot([0, 1], [0, 1], 'k--', label='Aleator (AUC=0.50)')
ax.set_title('Curbe ROC', fontsize=14)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend(loc='lower right', fontsize=9)
ax.grid(alpha=0.3)
salveaza_grafic(fig, 'curbe_roc.png')

# 5. Curbe Precision-Recall
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.flatten()
for idx, (nume, rez) in enumerate(rezultate.items()):
    y_prob_model             = artefacte[nume]['y_prob']
    precisii, recall_uri, _ = precision_recall_curve(y_test, y_prob_model)
    axes[idx].plot(recall_uri, precisii, color='darkorange', linewidth=2)
    axes[idx].scatter([rez['Recall']], [rez['Precision']],
                      color='black', zorder=5, s=80,
                      label=f"Prag 0.5: R={rez['Recall']}, P={rez['Precision']}")
    axes[idx].axvline(x=rez['Recall'],    color='red',  linestyle='--', alpha=0.6)
    axes[idx].axhline(y=rez['Precision'], color='blue', linestyle='--', alpha=0.6)
    axes[idx].set_title(f'{nume}\nAUC-PR={rez["AUC-PR"]} | F1={rez["F1-Score"]}', fontsize=10)
    axes[idx].set_xlabel('Recall')
    axes[idx].set_ylabel('Precision')
    axes[idx].set_xlim([0, 1])
    axes[idx].set_ylim([0, 1.05])
    axes[idx].legend(fontsize=7)
    axes[idx].grid(alpha=0.3)
axes[-1].set_visible(False)
plt.suptitle('Curbe Precision-Recall (punct negru = prag 0.5)', fontsize=13)
salveaza_grafic(fig, 'curbe_pr_separate.png')

# 6. Importanta variabilelor
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
pd.Series(artefacte["Random Forest"]["model"].feature_importances_,
          index=FEATURES).sort_values().plot(
    kind='barh', ax=axes[0], color='steelblue', edgecolor='black')
axes[0].set_title('Importanta Variabilelor — Random Forest')
axes[0].set_xlabel('Importanta')

pd.Series(artefacte["Decision Tree"]["model"].feature_importances_,
          index=FEATURES).sort_values().plot(
    kind='barh', ax=axes[1], color='green', edgecolor='black')
axes[1].set_title('Importanta Variabilelor — Decision Tree')
axes[1].set_xlabel('Importanta')

plt.suptitle('Importanta Variabilelor', fontsize=14)
salveaza_grafic(fig, 'importanta_variabile.png')

# 7. Curba de invatare MLP
fig, ax1  = plt.subplots(figsize=(10, 5))
epoci_axa = range(1, len(mlp.istoric_loss) + 1)

ax1.set_xlabel('Epoca')
ax1.set_ylabel('Train Loss', color='purple')
ax1.plot(epoci_axa, mlp.istoric_loss, 'o-', color='purple',
         linewidth=2, markersize=5, label='Train Loss')
ax1.tick_params(axis='y', labelcolor='purple')
ax1.grid(alpha=0.3)

ax2 = ax1.twinx()
ax2.set_ylabel('AUC-PR Validare', color='darkorange')
ax2.plot(epoci_axa, mlp.istoric_aucpr_val, 's--', color='darkorange',
         linewidth=2, markersize=5, label='AUC-PR Validare')
ax2.tick_params(axis='y', labelcolor='darkorange')

best_ep = int(np.argmax(mlp.istoric_aucpr_val)) + 1
ax2.axvline(x=best_ep, color='red', linestyle=':', alpha=0.7,
            label=f'Best epoca={best_ep}')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right', fontsize=9)
plt.title('Curba de Invatare MLP\n(Train Loss + AUC-PR Validare)', fontsize=13)
salveaza_grafic(fig, 'mlp_curba_invatare.png')

# 8. Distributia probabilitatilor
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()
for idx, (nume, rez) in enumerate(rezultate.items()):
    yp = artefacte[nume]['y_prob']
    axes[idx].hist(yp[y_test == 0], bins=50, alpha=0.6,
                   color='steelblue', label='Normal', density=True)
    axes[idx].hist(yp[y_test == 1], bins=50, alpha=0.8,
                   color='red', label='Frauda', density=True)
    axes[idx].axvline(x=0.5, color='black', linestyle='--', label='Prag 0.5')
    axes[idx].set_title(f'{nume}', fontsize=11)
    axes[idx].set_xlabel('Probabilitate frauda')
    axes[idx].set_ylabel('Densitate')
    axes[idx].legend(fontsize=7)
    axes[idx].grid(alpha=0.3)
axes[-1].set_visible(False)
plt.suptitle('Distributia Probabilitatilor (prag 0.5 marcat)', fontsize=13)
salveaza_grafic(fig, 'distributie_probabilitati.png')

# 9. Lift Curve
print("\n  Generez Lift Curves...")

fig, ax = plt.subplots(figsize=(11, 7))
culori_lift = ['steelblue', 'green', 'darkorange', 'crimson', 'purple']

for (nume, rez), culoare in zip(rezultate.items(), culori_lift):
    y_prob_lift = artefacte[nume]['y_prob']

    df_lift = pd.DataFrame({'y_true': y_test.values, 'y_prob': y_prob_lift})
    df_lift = df_lift.sort_values('y_prob', ascending=False).reset_index(drop=True)

    cum_fraude    = df_lift['y_true'].cumsum()
    total_fraude  = y_test.sum()
    pct_verificat = np.arange(1, len(df_lift) + 1) / len(df_lift)

    lift = ((cum_fraude / total_fraude) / pct_verificat).clip(upper=50)

    ax.plot(pct_verificat * 100, lift.values, label=nume, color=culoare, linewidth=2)

ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1.5, label='Aleator (Lift=1)')
ax.set_title('Lift Curve — Eficienta Investigatiei Fraudei', fontsize=13)
ax.set_xlabel('% Tranzactii Verificate (ordonate dupa scor descrescator)')
ax.set_ylabel('Lift (de cate ori mai eficient decat aleator)')
ax.legend(fontsize=9, loc='upper right')
ax.grid(alpha=0.3)
ax.set_xlim([0, 50])
salveaza_grafic(fig, 'lift_curve.png')


# =============================================================
# SECTIUNEA 11: CONCLUZIE FINALA
# =============================================================
print("\n" + "=" * 60)
print("SECTIUNEA 11: Concluzie")
print("=" * 60)

cel_mai_bun_f1  = max(rezultate, key=lambda x: rezultate[x]['F1-Score'])
cel_mai_bun_rec = max(rezultate, key=lambda x: rezultate[x]['Recall'])
cel_mai_bun_pr  = max(rezultate, key=lambda x: rezultate[x]['AUC-PR'])
cel_mai_mic_fnr = min(rezultate, key=lambda x: rezultate[x]['FNR'])

print(f"\n  Cel mai bun F1-Score          : {cel_mai_bun_f1}")
print(f"  Cel mai bun Recall            : {cel_mai_bun_rec}")
print(f"  Cel mai bun AUC-PR            : {cel_mai_bun_pr}")
print(f"  Cele mai putine fraude ratate : {cel_mai_mic_fnr}")

print(f"\n  Clasament dupa F1-Score:")
for nume in sorted(rezultate, key=lambda x: rezultate[x]['F1-Score'], reverse=True):
    print(f"    {nume:<25}: F1={rezultate[nume]['F1-Score']} | "
          f"Recall={rezultate[nume]['Recall']} | "
          f"AUC-PR={rezultate[nume]['AUC-PR']} | "
          f"FNR={rezultate[nume]['FNR']}")

print("\n" + "=" * 60)
print(f"Toate fisierele salvate in: {DIR_IESIRE}")
print("Grafice generate:")
grafice = [
    'eda_gen.png', 'eda_categorie.png', 'eda_varsta.png', 'eda_suma.png',
    'eda_ora.png', 'eda_harta.png', 'eda_state.png',
    'eda_corelatie.png', 'statistici_descriptive.png',
    'comparatie_metrici.png', 'comparatie_erori.png', 'comparatie_praguri.png',
    'matrici_confuzie.png', 'curbe_roc.png', 'curbe_pr_separate.png',
    'importanta_variabile.png', 'mlp_curba_invatare.png',
    'distributie_probabilitati.png', 'lift_curve.png',
]
for g in grafice:
    print(f"  {g}")
print("=" * 60)
print("Gata!")
