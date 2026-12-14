# modelos.py
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
)

def entrenar_y_evaluar(df_leido):
    print("\n--- INICIANDO ENTRENAMIENTO DE MODELOS ---")

    # 1. Separar características (4 categóricas) y etiqueta (buy)
    X = df_leido.drop(columns=['buy'])
    y = df_leido['buy']

    # 2. Codificar variables categóricas a enteros (0,1,2...)
    #    Se ajusta sobre TODA la X para conocer todas las categorías.
    encoder = OrdinalEncoder()
    X_encoded = encoder.fit_transform(X)

    # 3. Split estratificado 70/30
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.3, random_state=42, stratify=y
    )

    # 4. Modelos
    #    CategoricalNB: ideal para features categóricas (usa frecuencias)
    #    min_categories: define la cardinalidad de cada feature para evitar errores
    min_cats = [len(cats) for cats in encoder.categories_]
    bayes = CategoricalNB(min_categories=min_cats)

    #    Árbol con criterio 'entropy' (ganancia de información)
    arbol = DecisionTreeClassifier(criterion='entropy', random_state=42)

    # 5. Entrenar y predecir
    bayes.fit(X_train, y_train)
    pred_bayes = bayes.predict(X_test)

    arbol.fit(X_train, y_train)
    pred_arbol = arbol.predict(X_test)

    # 6. Métricas
    acc_bayes = accuracy_score(y_test, pred_bayes)
    f1_bayes  = f1_score(y_test, pred_bayes, average='macro')
    acc_arbol = accuracy_score(y_test, pred_arbol)
    f1_arbol  = f1_score(y_test, pred_arbol, average='macro')

    print(f"\n🎲 Naive Bayes (CategoricalNB): Accuracy {acc_bayes:.4f} | F1 {f1_bayes:.4f}")
    print(f"🌳 Árbol de Decisión:           Accuracy {acc_arbol:.4f} | F1 {f1_arbol:.4f}")

    # 7. Validación cruzada 5-fold
    cv_bayes = cross_val_score(CategoricalNB(min_categories=min_cats), X_encoded, y, cv=5)
    cv_arbol = cross_val_score(DecisionTreeClassifier(criterion='entropy', random_state=42),
                               X_encoded, y, cv=5)

    print(f"\nValidación Cruzada 5-fold:")
    print(f"   - Naive Bayes: {np.mean(cv_bayes):.4f} (+/- {np.std(cv_bayes):.4f})")
    print(f"   - Árbol:       {np.mean(cv_arbol):.4f} (+/- {np.std(cv_arbol):.4f})")

    # 8. Guardar métricas en CSV
    metricas = pd.DataFrame({
        'Modelo':      ['Naive Bayes (CategoricalNB)', 'Árbol de Decisión'],
        'Accuracy':    [acc_bayes, acc_arbol],
        'F1-Score':    [f1_bayes, f1_arbol],
        'CV_Accuracy': [np.mean(cv_bayes), np.mean(cv_arbol)]
    })
    metricas.to_csv("resultados/metricas_clientes.csv", index=False)

    # 9. Matrices de confusión
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    disp_bayes = ConfusionMatrixDisplay(
        confusion_matrix(y_test, pred_bayes, labels=['no', 'yes']),
        display_labels=['no', 'yes']
    )
    disp_bayes.plot(ax=axes[0], cmap='Purples', colorbar=False)
    axes[0].set_title("Matriz de Confusión: Naive Bayes")

    disp_arbol = ConfusionMatrixDisplay(
        confusion_matrix(y_test, pred_arbol, labels=['no', 'yes']),
        display_labels=['no', 'yes']
    )
    disp_arbol.plot(ax=axes[1], cmap='Greens', colorbar=False)
    axes[1].set_title("Matriz de Confusión: Árbol")

    plt.tight_layout()
    plt.savefig("figuras/matrices_confusion_clientes.png", dpi=150)
    plt.close()

    # 10. Gráfico comparativo de barras
    plt.figure(figsize=(8, 5))
    modelos = ['Naive Bayes', 'Árbol']
    x = np.arange(len(modelos))
    width = 0.35

    plt.bar(x - width/2, [acc_bayes, acc_arbol], width, label='Accuracy', color='#9b59b6')
    plt.bar(x + width/2, [f1_bayes, f1_arbol], width, label='F1-Score', color='#2ecc71')

    plt.ylabel('Puntuación')
    plt.title('Rendimiento en Clasificación de Compra de Ordenador')
    plt.xticks(x, modelos)
    plt.ylim(0, 1.1)
    plt.legend()

    for i, v in enumerate([acc_bayes, acc_arbol]):
        plt.text(i - width/2, v + 0.02, f"{v:.2f}", ha='center')
    for i, v in enumerate([f1_bayes, f1_arbol]):
        plt.text(i + width/2, v + 0.02, f"{v:.2f}", ha='center')

    plt.tight_layout()
    plt.savefig("figuras/comparacion_clientes.png", dpi=150)
    print("\nGráficos de resultados guardados en 'figuras'.")
    plt.show()
