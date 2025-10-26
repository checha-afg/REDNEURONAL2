import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Datos de entrenamiento
kilometros = np.array([0, 1, 5, 10, 20, 50, 100, 200], dtype=float)
millas = np.array([0, 0.621371, 3.10686, 6.21371, 12.4274, 31.0686, 62.1371, 124.274], dtype=float)

capa = tf.keras.layers.Dense(units=1, input_shape=[1])
modelo = tf.keras.Sequential([capa])

modelo.compile(
    optimizer=tf.keras.optimizers.Adam(0.1),
    loss='mean_squared_error'
)

print("Entrenando el modelo...")
historial = modelo.fit(kilometros, millas, epochs=700, verbose=False)
print("¡Modelo entrenado!")

valor = 150.0
prediccion = modelo.predict(np.array([[valor]]))
print(f"{valor} kilómetros son aproximadamente {prediccion[0][0]:.4f} millas.")

print("\nPesos del modelo:")
print(capa.get_weights())

plt.xlabel("Épocas")
plt.ylabel("Pérdida (Error cuadrático medio)")
plt.plot(historial.history['loss'])
plt.show()
