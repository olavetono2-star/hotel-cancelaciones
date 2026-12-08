# Predicción de cancelaciones de reservas de hotel

Trabajo final de analítica predictiva con la metodología CRISP-DM sobre el dataset *Hotel Booking Demand* de Kaggle (dos hoteles de Portugal, 2015 a 2017). El modelo estima, al confirmar una reserva, la probabilidad de que se cancele antes de la llegada, y la aplicación sugiere qué hacer con cada reserva.

**Aplicación:** https://hotel-cancelaciones-crispdm.streamlit.app

## Contenido

| Archivo | Qué es |
|---|---|
| `Modelo_cancelaciones_hotel.ipynb` | Parte 4: preparación, 5 modelos clásicos y 3 ensambles con validación cruzada y métrica F2, ajuste del umbral, ANOVA y Tukey, evaluación en prueba y serialización ([abrir en Colab](https://colab.research.google.com/github/olavetono2-star/hotel-cancelaciones/blob/main/Modelo_cancelaciones_hotel.ipynb)) |
| `Despliegue_cancelaciones_hotel.ipynb` | Parte 5: reservas nuevas, su preparación, la predicción y su interpretación, y los recursos de la aplicación ([abrir en Colab](https://colab.research.google.com/github/olavetono2-star/hotel-cancelaciones/blob/main/Despliegue_cancelaciones_hotel.ipynb)) |
| `app.py` | Aplicación de Streamlit: una reserva (con generador de reservas al azar), varias reservas por archivo, desempeño de los modelos y cómo funciona |
| `logica.py` | Preparación de reservas nuevas, bandas de riesgo, recomendaciones, nombres legibles de los códigos y generador de reservas al azar (la usan la aplicación y el notebook de despliegue) |
| `modelo_cancelaciones.joblib` | Pipeline completo del modelo elegido (red neuronal): imputación, escalado, SMOTENC, One Hot y modelo |
| `configuracion.joblib` | Variables, agencias conservadas, categorías y resultados de los ocho modelos |
| `recursos_app.joblib` | Respaldo de las recomendaciones, tabla de bandas, matriz de confusión, plantilla y ejemplo |
| `reservas_nuevas.csv` | 40 reservas nuevas (llegadas en 2027) usadas en la parte 5 |
| `hotel_bookings.csv` | Datos originales de Kaggle (119.390 reservas) |
| `requirements.txt` | Versiones exactas con las que se entrenó y se guardó el modelo |

## Resultados

La métrica principal es el **F2**, que pesa más la sensibilidad que la precisión: para el hotel es peor no detectar una cancelación (la habitación queda vacía) que dar una falsa alarma (una llamada o un recordatorio de más). A cada modelo se le eligió el umbral de decisión con predicciones fuera de pliegue en el entrenamiento, sin tocar la prueba.

| Modelo | F2 validación | Umbral | F2 prueba | Sensibilidad | Precisión | AUC-ROC |
|---|---|---|---|---|---|---|
| Gradient Boosting | 0,720 | 0,23 | 0,718 | 0,895 | 0,400 | 0,819 |
| Random Forest | 0,716 | 0,33 | 0,717 | 0,876 | 0,416 | 0,806 |
| Votación | 0,716 | 0,30 | 0,715 | 0,887 | 0,402 | 0,813 |
| **Red neuronal (elegido)** | 0,713 | 0,23 | 0,712 | 0,909 | 0,381 | 0,814 |
| Árbol de decisión | 0,702 | 0,24 | 0,698 | 0,891 | 0,374 | 0,778 |
| KNN | 0,695 | 0,32 | 0,697 | 0,895 | 0,370 | 0,788 |
| Regresión logística | 0,686 | 0,30 | 0,683 | 0,866 | 0,370 | 0,777 |
| Naive Bayes | 0,646 | 0,54 | 0,638 | 0,762 | 0,387 | 0,711 |

Ningún modelo sobreajusta. Tukey no encuentra diferencia significativa entre los cuatro primeros, así que, por la regla de elegir el más sencillo entre los empatados, se despliega la red neuronal con umbral 0,23. En prueba detecta 6.506 de las 7.155 cancelaciones (91 %) y deja escapar 649; con el umbral de 0,5 dejaba escapar 1.869. A cambio marca como posible cancelación el 66 % de las reservas, y por eso la aplicación agrupa las reservas en bandas de riesgo con acciones de distinto costo.

## Nombres de los códigos

En el dataset original los tipos de habitación (A a L) y las agencias (números) vienen anonimizados. La aplicación muestra nombres legibles: los de habitación se asignaron según la tarifa mediana y la ocupación de cada código en el histórico (por ejemplo, A es la estándar doble y G la suite familiar), y los de agencia son ficticios. Los archivos siguen usando los códigos originales. La equivalencia completa está en la pestaña «Cómo funciona».

## Correr en el computador

```
pip install -r requirements.txt
streamlit run app.py
```
