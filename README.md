# Proyecto Final - Predicción de Enfermedad Cardíaca

Sistema de Machine Learning para predecir enfermedad cardíaca usando Regresión Logística y Red Neuronal (MLP).

## 📊 Descripción

Este proyecto desarrolla un sistema de diagnóstico asistido por computadora que predice si un paciente tiene enfermedad cardíaca basándose en 13 características clínicas.

## 🛠️ Tecnologías

- **Python 3.11** - Lenguaje de programación
- **Scikit-learn** - Machine Learning (LogisticRegression, MLPClassifier)
- **Pandas** - Manipulación de datos
- **Flask** - API web
- **HTML/CSS/JS** - Interfaz de usuario

## 📁 Estructura del Proyecto

```
proyecto_final_ia/
├── app.py                 # API Flask con endpoints de predicción
├── templates/
│   └── index.html         # Frontend web interactivo
├── models/
│   ├── logreg.pkl        # Modelo Regresión Logística
│   ├── mlp.pkl           # Modelo Red Neuronal (MLP)
│   └── scaler.pkl        # StandardScaler para normalización
├── heart.dat             # Dataset de enfermedades cardíacas
├── requirements.txt      # Dependencias del proyecto
├── 1_Regresion_Logistica.ipynb  # Notebook de Regresión Logística
├── 2_Red_Neuronal.ipynb        # Notebook de Red Neuronal
└── README.md             # Este archivo
```

## 📈 Resultados del Modelo

| Modelo | Accuracy |
|--------|----------|
| Regresión Logística | **85.19%** |
| Red Neuronal (MLP) | **85.19%** |

## 🚀 Cómo Ejecutar Localmente

1. **Clonar el repositorio** (si lo tienes en GitHub):
```bash
git clone https://github.com/TU_USUARIO/proyecto-enfermedad-corazon.git
cd proyecto-enfermedad-corazon
```

2. **Instalar dependencias**:
```bash
pip install -r requirements.txt
```

3. **Ejecutar la aplicación**:
```bash
python app.py
```

4. **Abrir en el navegador**:
```
http://localhost:5000
```

## 🌐 Despliegue en Render

### Prerrequisitos
- Cuenta en [Render.com](https://render.com)
- Repositorio en GitHub con el código

### Pasos para Desplegar

1. **Subir a GitHub**:
```bash
git add .
git commit -m "Primer despliegue"
git push origin main
```

2. **Crear Web Service en Render**:
   - Ve a https://render.com
   - Click en "New" → "Web Service"
   - Conecta tu repositorio de GitHub
   - Configura:
     - **Build Command**: `pip install -r requirements.txt`
     - **Start Command**: `python app.py`
   - Click en "Create Web Service"

3. **Esperar a que cargue** (2-3 minutos)
4. ¡Listo! Tu aplicación estará disponible en una URL como `https://tu-proyecto.onrender.com`

## 💻 Uso de la Aplicación

### Predicción Individual
1. Selecciona el modelo (Regresión Logística o Red Neuronal)
2. Llena los 13 campos con los datos del paciente
3. Click en "Predecir"
4. Verás el diagnóstico y la probabilidad de confianza

### Predicción por Lotes
1. Prepara un archivo CSV con 14 columnas:
   - 13 features: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
   - 1 target (opcional): 0 = sano, 1 = enfermo
2. Sube el archivo CSV
3. Verás la matriz de confusión y métricas de evaluación

## 📝 Variables del Dataset

| Variable | Descripción | Valores |
|----------|------------|---------|
| age | Edad | años |
| sex | Sexo | 0=Femenino, 1=Masculino |
| cp | Tipo de dolor torácico | 1-4 |
| trestbps | Presión arterial en reposo | mmHg |
| chol | Colesterol sérico | mg/dl |
| fbs | Glucosa en ayunas > 120 mg/dl | 0=No, 1=Sí |
| restecg | Resultados ECG en reposo | 0-2 |
| thalach | Frecuencia cardíaca máxima | BPM |
| exang | Angina inducida por ejercicio | 0=No, 1=Sí |
| oldpeak | Depresión ST inducida | valor |
| slope | Pendiente del segmento ST | 1-3 |
| ca | Número de vasos principales | 0-3 |
| thal | Talasemia | 3, 6, 7 |

## 📄 Licencia

Este proyecto es para fines educativos.

## 👤 Autor

[Tu Nombre]