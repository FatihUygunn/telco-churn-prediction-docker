import time
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

DB_USER = "postgres"
DB_PASSWORD = "furfatmet123"
DB_HOST = "localhost"
DB_PORT = "5433"
DB_NAME = "proje"

engine = create_engine(f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}")


print("1. PostgreSQL veritabanına bağlanılıyor ve veriler çekiliyor...")
start_time = time.time()

query = "SELECT * FROM customers;"
df = pd.read_sql(query, engine)
print(f"   -> {len(df)} satır müşteri verisi başarıyla çekildi. ({time.time() - start_time:.3f} sn)")


print("\n2. Veri ön işleme adımları uygulanıyor...")

df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')

df['total_charges'] = df['total_charges'].fillna(0)

df['churn_numeric'] = df['churn'].map({'Yes': 1, 'No': 0})

customer_ids = df['customer_id']

X = df.drop(columns=['customer_id', 'churn', 'churn_numeric'])
y = df['churn_numeric']

X_encoded = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
    X_encoded, y, customer_ids, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"   -> Ön işleme tamamlandı. Toplam özellik (feature) sayısı: {X_train.shape[1]}")



print("\n3. Random Forest Sınıflandırma Modeli eğitiliyor...")
model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n" + "="*45)
print("MODEL PERFORMANS METRİKLERİ (TEST SETİ)")
print("="*45)
print(f"Accuracy  (Doğruluk)  : {acc:.4f}")
print(f"Precision (Kesinlik)  : {prec:.4f}")
print(f"Recall    (Duyarlılık): {rec:.4f}")
print(f"F1-Score              : {f1:.4f}")
print("="*45)



print("\n4. Model tahminleri PostgreSQL 'churn_predictions' tablosuna yazılıyor...")

predictions_df = pd.DataFrame({
    'customer_id': id_test.values,
    'actual_churn': y_test.values,
    'predicted_churn': y_pred,
    'churn_probability': np.round(y_prob, 4),
    'model_name': 'RandomForest_v1'
})

with engine.begin() as conn:
    conn.execute(text("TRUNCATE TABLE churn_predictions RESTART IDENTITY;"))

predictions_df.to_sql('churn_predictions', engine, if_exists='append', index=False)
print(f"   -> {len(predictions_df)} adet müşteri tahmini başarıyla veritabanına kaydedildi!")