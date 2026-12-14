# datos.py
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def generar_cliente():
    """
    Genera un cliente sintético con atributos categóricos y decide si compra.
    La decisión sigue una regla probabilística con ruido (no determinista),
    para que los modelos tengan patrones reales que aprender.
    """
    age     = np.random.choice(['youth', 'middle-aged', 'senior'], p=[0.30, 0.40, 0.30])
    income  = np.random.choice(['low', 'medium', 'high'],       p=[0.30, 0.40, 0.30])
    student = np.random.choice(['yes', 'no'],                   p=[0.30, 0.70])
    credit  = np.random.choice(['fair', 'excellent'],           p=[0.60, 0.40])

    # Puntuación latente según el perfil (regla de negocio simulada)
    score = 0
    if age == 'middle-aged': score += 2
    if age == 'senior':      score += 1
    if income == 'high':     score += 2
    if income == 'medium':   score += 1
    if student == 'yes':     score += 2
    if credit == 'fair':     score += 1

    # Probabilidad de compra (sigmoide centrada en score=3) + ruido
    prob_buy = 1 / (1 + np.exp(-(score - 3)))
    buy = 'yes' if np.random.random() < prob_buy else 'no'

    return age, income, student, credit, buy


def cargar_y_explorar_datos():
    print("--- GENERANDO DATASET DE CLIENTES (300 registros) ---")
    os.makedirs("datos", exist_ok=True)
    os.makedirs("resultados", exist_ok=True)
    os.makedirs("figuras", exist_ok=True)

    np.random.seed(42)          # reproducibilidad
    num_clientes = 300
    filas = [generar_cliente() for _ in range(num_clientes)]

    df = pd.DataFrame(
        filas,
        columns=["age", "income", "student", "credit", "buy"]
    )

    # Guardar y releer
    ruta_csv = "datos/clientes.csv"
    df.to_csv(ruta_csv, index=False)
    df_leido = pd.read_csv(ruta_csv)

    print(f"Dataset guardado en -> {ruta_csv}")
    print(f"Total de clientes simulados: {len(df_leido)}")
    print("\nDistribución de la variable objetivo 'buy':")
    print(df_leido["buy"].value_counts())

    # Resumen descriptivo
    resumen = df_leido.describe(include="all").T
    resumen.to_csv("resultados/resumen_clientes.csv")

    # Gráfico de distribución de la clase
    conteo = df_leido["buy"].value_counts()
    plt.figure(figsize=(6, 4))
    conteo.plot(kind="bar", color=["#4C72B0", "#C44E52"])
    plt.title("Distribución de la variable objetivo (compra)")
    plt.xlabel("¿Compró? (yes / no)")
    plt.ylabel("Cantidad de clientes")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("figuras/distribucion_clientes.png", dpi=150)
    plt.close()

    print("\nGráfico de exploración guardado en figuras/distribucion_clientes.png")
    return df_leido