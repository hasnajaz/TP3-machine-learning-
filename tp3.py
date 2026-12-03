import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
#1:Charger le dataset
df = pd.read_csv("TP3-transactions.csv")
#Afficher la taille
print("Taille du dataset :", df.shape)
#Afficher les 5 premières lignes
print(df.head())
#Afficher les types des colonnes
print(df.dtypes)
# 2: Compter les opérations répétées
nb_repet = df["id_operation"].duplicated().sum()
print("Nombre de répétitions :", nb_repet )
#Compter les vrais doublons
nb_doublons = df.duplicated().sum()
print("Nombre de vrais doublons :", nb_doublons)
#Supprimer les vrais doublons
df = df.drop_duplicates()
#Afficher le nombre de lignes restantes
print("Nombre de lignes restantes :", len(df))
#3: Compter les transactions
nb = df["fraude"].value_counts()
#Calculer les pourcentages
pourcentages = df["fraude"].value_counts(normalize=True) * 100
#Créer un tableau
resultats = pd.DataFrame({
    "Nombre": nb,
    "Pourcentage": pourcentages})
resultats.index = ["Normale" if i == 0 else "Fraude"for i in resultats.index]
print(resultats)
#Créer un graphique
plt.bar(resultats.index, resultats["Nombre"])
plt.title("Répartition des transactions")
plt.xlabel("Type de transaction")
plt.ylabel("Nombre de transactions")
plt.show()
# 4:Colonnes à exclure
colonnes = ["id_operation","id_client","resultat_enquete","fraude"]
X = df.drop(columns=colonnes)
print("Colonnes conservées dans X :",X.columns)
print("Taille de X :", X.shape)
from sklearn.model_selection import train_test_split
# 5: Creer X et y
y = df["fraude"]
#Premiere separation : 60% train et 40% reste
X_train, X_temp, y_train, y_temp = train_test_split(X, y,test_size=0.4,random_state=42,stratify=y)
#  Deuxieme separation : 20% validation et 20% test
X_val, X_test, y_val, y_test = train_test_split( X_temp, y_temp,test_size=0.5,random_state=42,stratify=y_temp)
# 6:Fonction pour calculer le pourcentage de fraude
def pourcentage_fraude(y):
    return (y.value_counts(normalize=True) * 100).get(1, 0)
# Calculer le pourcentage dans chaque ensemble
print("Fraude dans Train :", round(pourcentage_fraude(y_train), 2), "%")
print("Fraude dans Validation :",round(pourcentage_fraude(y_val), 2), "%")
print("Fraude dans Test :",round(pourcentage_fraude(y_test), 2), "%")
#7:construire le pretraitement avec columntransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
num = [ "montant_dh", "anciennete_mois", "nb_ops_24h", "heure"]
cat = ["canal","appareil","region","international"]
num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())])
cat_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))])
preprocessor = ColumnTransformer(transformers=[
    ("num", num_transformer, num),
    ("cat", cat_transformer, cat)])
X_train_prepared = preprocessor.fit_transform(X_train)
X_val_prepared = preprocessor.transform(X_val)
X_test_prepared = preprocessor.transform(X_test)
#8:
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
dummy_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DummyClassifier(strategy="most_frequent"))])
dummy_model.fit(X_train, y_train)
y_pred_dummy = dummy_model.predict(X_val)
accuracy = accuracy_score(y_val, y_pred_dummy)
recall = recall_score(y_val, y_pred_dummy)
print("Accuracy :", round(accuracy, 4))
print("Recall :", round(recall, 4))
#9:
from sklearn.neighbors import KNeighborsClassifier
knn3 = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", KNeighborsClassifier(n_neighbors=3))])
knn11 = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", KNeighborsClassifier(n_neighbors=11))])
knn3.fit(X_train, y_train)
knn11.fit(X_train, y_train)
y_pred_knn3 = knn3.predict(X_val)
y_pred_knn11 = knn11.predict(X_val)
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
for name, y_pred in [
    ("KNN k=3", y_pred_knn3),
    ("KNN k=11", y_pred_knn11)]:
 print(name)
 print("Accuracy :", accuracy_score(y_val, y_pred))
 print("Precision:", precision_score(y_val, y_pred, zero_division=0))
 print("Recall   :", recall_score(y_val, y_pred, zero_division=0))
print("F1       :", f1_score(y_val, y_pred, zero_division=0))
    #10
from sklearn.tree import DecisionTreeClassifier
tree3 = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(max_depth=3,random_state=42 ))])
tree_none = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(max_depth=None,random_state=42))])
tree3.fit(X_train, y_train)
tree_none.fit(X_train, y_train)
for name, model in [
    ("Tree depth=3", tree3),
    ("Tree depth=None", tree_none)]:
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
print(name)
print("Train F1:",f1_score(y_train, y_train_pred, zero_division=0) )
print("Validation F1:",f1_score(y_val, y_val_pred, zero_division=0))
#11
from sklearn.svm import SVC
svm_linear = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", SVC(kernel="linear"))])
svm_linear.fit(X_train, y_train)
y_pred_svm = svm_linear.predict(X_val)
#12
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score)
models = {
    "Dummy": dummy_model,
    "KNN k=3": knn3,
    "KNN k=11": knn11,
    "Tree depth=3": tree3,
    "Tree depth=None": tree_none,
    "SVM linear": svm_linear
}
results = []
for name, model in models.items():
    y_pred = model.predict(X_val)
    results.append({
        "Modèle": name,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score( y_val, y_pred, zero_division=0),
        "Recall": recall_score(y_val, y_pred, zero_division=0),
        "F1": f1_score(y_val, y_pred, zero_division=0)})
results_df = pd.DataFrame(results)
print(results_df)
#partie 3
#13
from sklearn.metrics import confusion_matrix
y_pred_tree = tree_none.predict(X_val)
cm = confusion_matrix(y_val, y_pred_tree)
print("Matrice de confusion :")
print(cm)
VN, FP, FN, VP = cm.ravel()
print("VN :", VN)
print("FP :", FP)
print("FN :", FN)
print("VP :", VP)
 #14
 #15
 #16
thresholds = [0.3, 0.5, 0.7]
proba = tree_none.predict_proba(X_val)[:, 1]
for threshold in thresholds:
    y_pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_val, y_pred)
    VN, FP, FN, VP = cm.ravel()
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0 )
    print("\nThreshold :", threshold)
    print("FP :", FP)
    print("FN :", FN)
    print("Precision :", precision)
    print("Recall :", recall)
 #17
 #18
 #partie 4
 #19
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
k_values = [1, 3, 5, 11, 21]
train_f1 = []
val_f1 = []
for k in k_values:
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", KNeighborsClassifier(n_neighbors=k))])
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    train_f1.append(f1_score(y_train, y_train_pred, zero_division=0))
    val_f1.append(f1_score(y_val, y_val_pred, zero_division=0))
plt.plot(k_values, train_f1, marker="o", label="Train")
plt.plot(k_values, val_f1, marker="o", label="Validation")
plt.xlabel("k")
plt.ylabel("F1")
plt.title("F1 selon la valeur de k")
plt.legend()
plt.show()
    #20
from sklearn.tree import DecisionTreeClassifier
depth_values = [2, 4, 8, None]
train_f1_tree = []
val_f1_tree = []
for depth in depth_values:
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(max_depth=depth,random_state=42))])
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    train_f1_tree.append(f1_score(y_train, y_train_pred, zero_division=0))
    val_f1_tree.append(f1_score(y_val, y_val_pred, zero_division=0))
print(train_f1_tree)
print(val_f1_tree)
#graphic
labels = ["2", "4", "8", "None"]
plt.plot(labels, train_f1_tree, marker="o", label="Train")
plt.plot(labels, val_f1_tree, marker="o", label="Validation")
plt.xlabel("max_depth")
plt.ylabel("F1")
plt.title("F1 selon la profondeur de l'arbre")
plt.legend()
plt.show()
#21
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_score
cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
knn5 = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", KNeighborsClassifier(n_neighbors=5))])
scores = cross_val_score(knn5,X_train,y_train,cv=cv,scoring="f1")
print("Scores F1 :", scores)
print("Moyenne F1 :", scores.mean())
print("Écart-type :", scores.std())
#22
#gride knn
from sklearn.model_selection import GridSearchCV
knn = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", KNeighborsClassifier())])
param_grid = {
    "classifier__n_neighbors": [3, 5, 9, 15]}
grid_knn = GridSearchCV(
    estimator=knn,
    param_grid=param_grid,
    scoring="f1",
    cv=cv)
grid_knn.fit(X_train, y_train)
print(grid_knn.best_params_)
print(grid_knn.best_score_)
#gride arber
tree = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))])
param_grid_tree = {
    "classifier__max_depth": [2, 4, 6, 8]}
grid_tree = GridSearchCV(
    estimator=tree,
    param_grid=param_grid_tree,
    scoring="f1",
    cv=cv)
grid_tree.fit(X_train, y_train)
print(grid_tree.best_params_)
print(grid_tree.best_score_)
#23
X_train_final = pd.concat([X_train, X_val])
y_train_final = pd.concat([y_train, y_val])
final_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", KNeighborsClassifier(
        n_neighbors=9
    ))])
final_model.fit( X_train_final, y_train_final)
y_test_pred = final_model.predict(X_test)
print("Accuracy :", accuracy_score(y_test, y_test_pred))
print("Precision:", precision_score(
    y_test, y_test_pred, zero_division=0))
print("Recall :", recall_score(y_test, y_test_pred, zero_division=0))
print("F1 :", f1_score(y_test, y_test_pred, zero_division=0))
# ================= PARTIE 5 =================
# 25: Charger et nettoyer la cible manquante
df_log = pd.read_csv("TP3-logements.csv")
print("Taille initiale :", df_log.shape)
print(df_log.head())
print(df_log.dtypes)
print("Valeurs manquantes :\n", df_log.isnull().sum())
# Supprimer la ligne où la cible prix_dh est manquante (L0508)
df_log = df_log.dropna(subset=["prix_dh"])
y = df_log["prix_dh"]
X = df_log.drop(columns=["prix_dh", "id_logement"])
num = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat = ["quartier"]
print("Variables numériques :", num)
print("Variable catégorielle :", cat)
# 26: Séparation 60% / 20% / 20% sans stratification
from sklearn.model_selection import train_test_split
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
# 27: Modèle de référence DummyRegressor
from sklearn.dummy import DummyRegressor
dummy_reg = DummyRegressor(strategy="mean")
dummy_reg.fit(X_train, y_train)
y_pred_dummy = dummy_reg.predict(X_val)
# 28: Pipeline et LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())])
cat_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))])
preprocessor_reg = ColumnTransformer(transformers=[
    ("num", num_transformer, num),
    ("cat", cat_transformer, cat)])
linear_model = Pipeline(steps=[
    ("preprocessor", preprocessor_reg),
    ("regressor", LinearRegression())])
linear_model.fit(X_train, y_train)
y_val_pred = linear_model.predict(X_val)
comparaison = pd.DataFrame({
    "prix_reel": y_val.iloc[:7].values,
    "prix_predit": np.round(y_val_pred[:7], 2)})
print("\nComparaison prix réel vs prédit (LinearRegression) :")
print(comparaison)
# 29: Métriques sur la validation
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
mae = mean_absolute_error(y_val, y_val_pred)
mse = mean_squared_error(y_val, y_val_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_val, y_val_pred)
print("\n--- Métriques LinearRegression (Validation) ---")
print("MAE :", round(mae, 2))
print("MSE :", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2  :", round(r2, 4))
# 30: DecisionTreeRegressor avec différentes profondeurs
from sklearn.tree import DecisionTreeRegressor
depths = [2, 5, None]
rmse_val_dict = {}
print("\n--- Comparaison DecisionTreeRegressor ---")
for depth in depths:
    model = Pipeline(steps=[
        ("preprocessor", preprocessor_reg),
        ("regressor", DecisionTreeRegressor(max_depth=depth, random_state=42))])
model.fit(X_train, y_train)
pred_train = model.predict(X_train)
pred_val = model.predict(X_val)
rmse_train = np.sqrt(mean_squared_error(y_train, pred_train))
rmse_val_tree = np.sqrt(mean_squared_error(y_val, pred_val))
rmse_val_dict[depth] = rmse_val_tree
print(f"Depth : {depth} | RMSE train : {rmse_train:.2f} | RMSE validation : {rmse_val_tree:.2f}")
# 31: Analyse sur 3 logements
erreurs = np.abs(y_val.values - y_val_pred)
resultats = pd.DataFrame({
    "surface": X_val["surface_m2"].values,
    "quartier": X_val["quartier"].values,
    "prix_reel": y_val.values,
    "prix_predit": np.round(y_val_pred, 2),
    "erreur_absolue": np.round(erreurs, 2)})
print("\nAnalyse sur 3 logements :")
print(resultats.head(3))
# 32: Comparaison sur validation, réentraînement sur train+val et évaluation finale sur test
print("\n--- Récapitulatif RMSE Validation ---")
print("LinearRegression RMSE :", round(rmse, 2))
print("Tree depth=2 RMSE     :", round(rmse_val_dict[2], 2))
print("Tree depth=5 RMSE     :", round(rmse_val_dict[5], 2))
print("Tree depth=None RMSE  :", round(rmse_val_dict[None], 2))
# Le meilleur modèle sur validation est LinearRegression
best_model = Pipeline(steps=[
    ("preprocessor", preprocessor_reg),
    ("regressor", LinearRegression())])
X_train_final = pd.concat([X_train, X_val])
y_train_final = pd.concat([y_train, y_val])
best_model.fit(X_train_final, y_train_final)
y_test_pred = best_model.predict(X_test)
mae_test = mean_absolute_error(y_test, y_test_pred)
mse_test = mean_squared_error(y_test, y_test_pred)
rmse_test = np.sqrt(mse_test)
r2_test = r2_score(y_test, y_test_pred)
print("\n--- Évaluation finale sur Test (LinearRegression) ---")
print("MAE :", round(mae_test, 2))
print("MSE :", round(mse_test, 2))
print("RMSE:", round(rmse_test, 2))
print("R2  :", round(r2_test, 4))
# Comparaison avec DummyRegressor sur Test
dummy_final = DummyRegressor(strategy="mean")
dummy_final.fit(X_train_final, y_train_final)
dummy_test_pred = dummy_final.predict(X_test)
dummy_rmse = np.sqrt(mean_squared_error(y_test, dummy_test_pred))
dummy_r2 = r2_score(y_test, dummy_test_pred)
print("\n--- DummyRegressor sur Test ---")
print("Dummy RMSE :", round(dummy_rmse, 2))
print("Dummy R2   :", round(dummy_r2, 4))