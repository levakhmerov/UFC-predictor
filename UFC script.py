import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("UFC_cleaned.csv")

#Just checking the data here
#  print("Dataset Shape:", df.shape)
# print("\nFirst few columns:", df.columns[:10].tolist())
# print("\nTarget variable (winner):")
# print(df['winner'].value_counts)
# print(df.head())

# df['date'] = pd.to_datetime(df['date'])
# print(f"\nDate range: {df['date'].min()} to {df['date'].max()}")

# print(f"\nData types:")
# print(df.dtypes.value_counts())

# key_features = ['r_wins-b_wins', 'r_height-b_height', 'r_reach-b_reach']
# print(f"\nSample of key differential features:")
# print(df[key_features].describe())

print("\n" + "="*50)
print("UFC RANDOM FOREST MODEL BY LEV")
print("="*50)

columns_drop = ['date', 'winner', 'method']
if '' in df.columns:
    columns_drop.append('')

X = df.drop(columns = columns_drop)
FX = df['winner']

print(f"Feats: {X.shape[1]} columns")
print(f"Target: {len(FX)} fights")

X = X.fillna(0)

split = int(len(df) * 0.8)
X_train = X.iloc[:split]
X_test = X.iloc[split:]
FX_train = FX.iloc[:split]
FX_test = FX.iloc[split:]

print(f"\nTraining fights: {len(X_train)}")
print(f"Testing fights: {len(X_test)}")

print("\n" + "="*50)
print("TRAIN RANDOM FORREST")
print("="*50)

rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)

print("Training.......")
rf_model.fit(X_train, FX_train)

FX_pred = rf_model.predict(X_test)
accuracy = accuracy_score(FX_test, FX_pred)

print(f"\n Results:")
print(f"Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")

print(f"\nFirst 10 predictions vs actual:")
for i in range(10):
    print(f"Fight {i+1}: Predicted={FX_pred[i]}, Actual={FX_test.iloc[i]}")

print("\n" + "="*50)
print("IS MY MODEL GOOD?")
print("="*50)

feature_importance = rf_model.feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({'feature': feature_names, 'importance': feature_importance}).sort_values('importance', ascending = False)

print("Top 10 most important features:")
print("~"*30)
for i in range(10):
    feature = importance_df.iloc[i]['feature']
    importance = importance_df.iloc[i]['importance']
    print(f"{i+1:2d}. {feature:<25} {importance:.4f}")

# plt.figure(figsize=(10,6))
# top_10 = importance_df.head(10)
# plt.barh(top_10['feature'], top_10['importance'])
# plt.xlabel('Feature Importance')
# plt.title('Most Important Features To Predict UFC Fights, According to Lev')
# plt.gca().invert_yaxis()
# plt.tight_layout()
# plt.show()

print("\n" + "="*50)
print("MODEL ANALYSIS")
print("="*50)

striking_features = [col for col in importance_df['feature'][:10] if 'landed' in col or 'str' in col]
physical_features = [col for col in importance_df['feature'][:10] if 'height' in col or 'reach' in col or 'weight' in col]
experience_features = [col for col in importance_df['feature'][:10] if 'wins' in col or 'losses' in col]

print(f"Top 10 features breakdown:")
print(f"Striking/Performance: {len(striking_features)} features")
print(f"Physical attributes: {len(physical_features)} features") 
print(f"Experience/Record: {len(experience_features)} features")

print(f"\nStriking features in top 10: {striking_features}")


print(f"\n Big Mistake:")
print(f"'landed' stats not available pre fight")

pre_fight_features = [col for col in X.columns if 'wins' in col or 'height' in col or 'reach' in col or 'weight' in col or 'stance' in col]
in_fight_features = [col for col in X.columns if 'landed' in col or 'kd' in col or 'ctrl' in col]

print(f"\nFeature categories in my data:")
print(f"Pre-fight features (usable for prediction): {len(pre_fight_features)}")
print(f"In-fight features (results of fight): {len(in_fight_features)}")

print(f"\nSome pre-fight features: {pre_fight_features[:5]}")
print(f"Some in-fight features: {in_fight_features[:5]}")


print("\n" + "="*50)
print("BUILDING TRUE PREDICTIVE MODEL")
print("="*50)

all_features = [col for col in df.columns if col not in ['date', 'winner', 'method','']]

predictive_features = ['Country', 'division', 'title_fight','r_wins-b_wins', 'r_losses-b_losses', 'r_draws-b_draws', 'r_height-b_height', 'r_weight-b_weight', 'r_reach-b_reach', 'stance_scenario', 'r_dob-b_dob', 'r_splm-b_splm', 'r_sapm-b_sapm', 'r_str_def-b_str_def', 'r_td_avg-b_td_avg', 'r_td_def-b_td_def', 'r_sub_avg-b_sub_avg']
removed_features = ['r_sig_str_atmpted-b_sig_str_atmpted', 'r_total_str_atmpted-b_total_str_atmpted', 'r_td_atmpted-b_td_atmpted', 'r_head_atmpted-b_head_atmpted', 'r_body_atmpted-b_body_atmpted', 'r_leg_atmpted-b_leg_atmpted', 'r_dist_atmpted-b_dist_atmpted', 'r_clinch_atmpted-b_clinch_atmpted', 'r_ground_atmpted-b_ground_atmpted']


print(f"Original features: {len(all_features)}")
print(f"Removed in-fight features: {len(removed_features)}")
print(f"Predictive features remaining: {len(predictive_features)}")

print(f"\nRemaining predictive features:")
print(predictive_features)

X_clean = df[predictive_features].fillna(0)
X_clean_train = X_clean.iloc[:split]
X_clean_test = X_clean.iloc[split:]

print(f"\nTraining TRUE predictive model...")
rf_clean = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

rf_clean.fit(X_clean_train, FX_train)
FX_pred_clean = rf_clean.predict(X_clean_test)
accuracy_clean = accuracy_score(FX_test, FX_pred_clean)

feature_importance2 = rf_clean.feature_importances_
feature_names2 = X_clean.columns

importance2_df = pd.DataFrame({'feature': feature_names2, 'importance': feature_importance2}).sort_values('importance', ascending = False)

print("Top 10 most important features:")
print("~"*30)
for i in range(10):
    feature = importance2_df.iloc[i]['feature']
    importance = importance2_df.iloc[i]['importance']
    print(f"{i+1:2d}. {feature:<25} {importance:.4f}")

print(f"\nModel Comparison:")
print("=" * 40)
print(f"BROKEN Model (with in-fight stats): {accuracy:.3f} ({accuracy*100:.1f}%)")
print(f"TRUE Predictive Model:              {accuracy_clean:.3f} ({accuracy_clean*100:.1f}%)")
print(f"Difference: {(accuracy - accuracy_clean)*100:.1f} percentage points")