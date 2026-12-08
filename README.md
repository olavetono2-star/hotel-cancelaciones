# Predicción de cancelaciones de reservas de hotel

Trabajo final de analítica predictiva con la metodología CRISP-DM sobre el dataset *Hotel Booking Demand* de Kaggle (dos hoteles de Portugal, 2015 a 2017). El modelo estima, al confirmar una reserva, la probabilidad de que se cancele antes de la llegada, y la aplicación sugiere qué hacer con cada reserva.

**Aplicación:** https://hotel-cancelaciones-crispdm.streamlit.app

## Contenido

| Archivo | Qué es |
|---|---|
| `Modelo_cancelaciones_hotel.ipynb` | Parte 4: preparación, 5 modelos clásicos y 3 ensambles con validación cruzada, ANOVA y Tukey, evaluación en prueba y serialización ([abrir en Colab](https://colab.research.google.com/github/olavetono2-star/hotel-cancelaciones/blob/main/Modelo_cancelaciones_hotel.ipynb)) |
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

| Modelo | F1 validación | Diagnóstico | F1 prueba | AUC-ROC prueba |
|---|---|---|---|---|
| **Red neuronal (elegido)** | 0,609 | Sin sobreajuste | 0,608 | 0,816 |
| Votación | 0,613 | Sin sobreajuste | 0,615 | 0,817 |
| Random Forest | 0,618 | Sobreajuste | 0,621 | 0,826 |
| Gradient Boosting | 0,618 | Sobreajuste leve | 0,621 | 0,827 |
| Árbol de decisión | 0,590 | Sin sobreajuste | 0,579 | 0,794 |
| Regresión logística | 0,574 | Sin sobreajuste | 0,572 | 0,777 |
| KNN | 0,570 | Sobreajuste leve | 0,573 | 0,783 |
| Naive Bayes | 0,515 | Sin sobreajuste | 0,512 | 0,711 |

La votación tiene el mayor F1 en validación entre los modelos sin sobreajuste, pero Tukey no encuentra diferencia significativa con la red neuronal (p = 0,93). Por la regla de elegir el más sencillo entre los empatados, se despliega la red neuronal.

## Nombres de los códigos

En el dataset original los tipos de habitación (A a L) y las agencias (números) vienen anonimizados. La aplicación muestra nombres legibles: los de habitación se asignaron según la tarifa mediana y la ocupación de cada código en el histórico (por ejemplo, A es la estándar doble y G la suite familiar), y los de agencia son ficticios. Los archivos siguen usando los códigos originales. La equivalencia completa está en la pestaña «Cómo funciona».

## Correr en el computador

```
pip install -r requirements.txt
streamlit run app.py
```
