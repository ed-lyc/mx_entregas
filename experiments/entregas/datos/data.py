import pandas as pd
import numpy as np

np.random.seed(42)

def generar_evento():
    return {
        "distancia_km": round(np.random.uniform(1, 100), 2),
        "vehiculo_tipo": np.random.choice(["camion", "furgoneta", "moto"]),
        "hora_dia": np.random.randint(6, 22),
        "clima": np.random.choice(["normal", "lluvia"], p=[0.75, 0.25])
    }

df = pd.DataFrame([generar_evento() for _ in range(800)])

# Regla simplificada para simular retrasos
condicion_1 = df["distancia_km"] > 60
condicion_2 = (df["hora_dia"].between(17, 20)) & (df["clima"] == "lluvia")
condicion_3 = (df["vehiculo_tipo"] == "moto") & (df["distancia_km"] > 40)

df["retraso"] = (condicion_1 | condicion_2 | condicion_3).astype(int)
df.to_csv("entregas_candidatos.csv", index=False)
print(df.head())
