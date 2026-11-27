# =====================================================
# UIII Act 7 - Ejercicio 43 tiempo en una maratón | Kilómetros semanales recorridos
# Alumno: Marco Morquecho Lista: 43  NC: 1440
# Predicción de TIEMPO EN MARATÓN a partir de KM SEMANALES
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 30 corredores)
np.random.seed(43)  # Semilla con número de lista 43

# Kilómetros semanales recorridos (entre 20 km y 100 km)
km_semanales = np.random.uniform(20, 100, 30)

# Tiempo de maratón en minutos (relación inversa: más entrenamiento = menos tiempo)
# Fórmula base: Tiempo ≈ 330 - 1.4 * km_semanales + ruido realista
tiempo_maraton = 330 - 1.4 * km_semanales + np.random.normal(0, 8, 30)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Km_Semanales': km_semanales,
    'Tiempo_Minutos': tiempo_maraton
})

print("📊 Primeros 5 registros de corredores:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" (80%) Y "PRUEBA" (20%)
X = datos[['Km_Semanales']]   # Variable independiente (matriz)
y = datos['Tiempo_Minutos']   # Variable dependiente (vector)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=43
)

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5️⃣ HACER PREDICCIONES CON DATOS DE PRUEBA
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Tiempo = {modelo.intercept_:.2f} + ({modelo.coef_[0]:.2f} * Km_Semanales)")

# 7️⃣ PREDECIR UN CASO NUEVO
nuevo_entrenamiento = np.array([[65]])  # Corredor que entrena 65 km/semana
tiempo_predicho = modelo.predict(nuevo_entrenamiento)
horas = int(tiempo_predicho[0] // 60)
minutos = int(tiempo_predicho[0] % 60)

print(f"\n🏃 Para un corredor que entrena 65 km/semana:")
print(f"   Tiempo predicho: {tiempo_predicho[0]:.2f} minutos ({horas}h {minutos}min)")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Km_Semanales'], y=y_train,
                color='blue', s=80, label='Entrenamiento (80%)')
sns.scatterplot(x=X_test['Km_Semanales'], y=y_test,
                color='red', s=80, label='Prueba (20%)', marker='X')

# Línea de regresión
x_linea = np.linspace(20, 100, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la nueva predicción (65 km/semana)
plt.scatter(65, tiempo_predicho, color='orange',
            s=180, marker='*', zorder=5, label='Nueva predicción (65 km)')

plt.title('🏃 Predicción de Tiempo en Maratón vs. Kilómetros Semanales (Lista #43)',
          fontsize=13, fontweight='bold')
plt.xlabel('Kilómetros Semanales Recorridos (km)')
plt.ylabel('Tiempo en Maratón (minutos)')
plt.legend()
plt.tight_layout()
plt.show()

print("Marco morquecho nc 1440 num de lista 43")
