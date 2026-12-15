Predicción de Compra de Ordenador con Naïve Bayes y Árbol de Decisión

Proyecto final de **Inteligencia Artificial** que compara dos algoritmos de clasificación supervisada —**Naïve Bayes (`CategoricalNB`)** y **Árbol de Decisión (`entropy`)**— para predecir si un cliente comprará o no un ordenador a partir de su perfil demográfico y financiero.

---

## 🎯 Problemática

Predecir la intención de compra de un cliente (`buy = yes/no`) a partir de cuatro atributos categóricos:

| Variable | Valores posibles |
|---|---|
| `age` | `youth`, `middle-aged`, `senior` |
| `income` | `low`, `medium`, `high` |
| `student` | `yes`, `no` |
| `credit` | `fair`, `excellent` |

**Tipo de tarea:** clasificación binaria supervisada.  
**Valor práctico:** priorizar clientes con mayor probabilidad de compra para optimizar campañas comerciales.

---

## 🧠 Algoritmos comparados

| Algoritmo | Implementación | Paradigma |
|---|---|---|
| **Naïve Bayes** | `CategoricalNB(min_categories=[3,3,2,2])` | Probabilístico (Teorema de Bayes) |
| **Árbol de Decisión** | `DecisionTreeClassifier(criterion='entropy')` | Lógico / simbólico (ganancia de información) |
