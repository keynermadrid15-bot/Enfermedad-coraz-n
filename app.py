from flask import Flask, request, jsonify, render_template, redirect
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

app = Flask(__name__, template_folder='templates')

# Cargar modelos
logreg = joblib.load('models/logreg.pkl')
mlp    = joblib.load('models/mlp.pkl')
scaler = joblib.load('models/scaler.pkl')

# Features esperados (en orden)
FEATURE_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]
N_FEATURES = len(FEATURE_NAMES)   # 13


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: interpreta cualquier DataFrame y extrae X e y_true
# ─────────────────────────────────────────────────────────────────────────────
def extraer_X_y(df):
    """
    Acepta un DataFrame con cualquier estructura y devuelve (X, y_true, info).

    Estrategia de detección (en orden de prioridad):
      1. Columnas con los nombres exactos de FEATURE_NAMES  → usa por nombre
      2. Columnas con nombres exactos PERO en otro orden     → reordena
      3. Al menos 13 columnas numéricas                      → usa posicional
      4. Menos de 13 columnas                               → error

    La columna target se detecta si:
      - Se llama 'target', 'label', 'clase', 'class', 'y', 'diagnosis'
      - Es la última columna y el DF tiene exactamente N_FEATURES + 1 cols
    """
    cols = list(df.columns)
    info_lines = []

    # ── Detectar columna target ──────────────────────────────────────────
    TARGET_ALIASES = {'target', 'label', 'clase', 'class', 'y',
                      'diagnosis', 'output', 'resultado'}
    target_col = None

    # Por nombre
    for c in cols:
        if c.lower() in TARGET_ALIASES:
            target_col = c
            break

    # Por posición: última columna si el total es N_FEATURES + 1
    if target_col is None and len(cols) == N_FEATURES + 1:
        target_col = cols[-1]
        info_lines.append(
            f"Columna target detectada por posición: '{target_col}'"
        )

    # Separar target del resto
    if target_col:
        y_true = df[target_col].values
        df_feat = df.drop(columns=[target_col])
        info_lines.append(f"Target: '{target_col}' ({len(y_true)} valores)")
    else:
        y_true = None
        df_feat = df.copy()
        info_lines.append("Sin columna target — solo se generarán predicciones.")

    # ── Detectar features ─────────────────────────────────────────────────
    feat_cols = list(df_feat.columns)
    features_lower = [f.lower() for f in feat_cols]
    expected_lower = [f.lower() for f in FEATURE_NAMES]

    # Caso 1: nombres exactos en orden correcto
    if features_lower == expected_lower:
        X = df_feat[feat_cols].values
        info_lines.append("✅ Columnas reconocidas por nombre (orden correcto).")

    # Caso 2: nombres exactos pero en otro orden → reordenar
    elif set(features_lower) == set(expected_lower):
        col_map = {f.lower(): f for f in feat_cols}
        ordered = [col_map[e] for e in expected_lower]
        X = df_feat[ordered].values
        info_lines.append(
            "✅ Columnas reconocidas por nombre (reordenadas automáticamente)."
        )

    # Caso 3: no hay nombres coincidentes → posicional
    elif len(df_feat.columns) >= N_FEATURES:
        X = df_feat.iloc[:, :N_FEATURES].values
        info_lines.append(
            f"⚠️ Columnas no reconocidas → se usaron las primeras {N_FEATURES} "
            f"columnas en orden posicional.\n"
            f"   Columnas detectadas: {feat_cols[:N_FEATURES]}"
        )

    else:
        raise ValueError(
            f"El archivo tiene solo {len(df_feat.columns)} columnas de features. "
            f"Se necesitan al menos {N_FEATURES}."
        )

    # Convertir a float (puede venir como object si hay strings)
    try:
        X = X.astype(float)
    except ValueError as e:
        raise ValueError(
            f"Hay valores no numéricos en las columnas de features: {e}"
        )

    return X, y_true, "\n".join(info_lines)


# ─────────────────────────────────────────────────────────────────────────────
def seleccionar_modelo(tipo):
    return mlp if tipo == 'mlp' else logreg


# ─────────────────────────────────────────────────────────────────────────────
# RUTAS
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    tab = request.args.get('tab', 'individual')
    return render_template('index.html', tab=tab)


@app.route('/clean')
def clean():
    return redirect('/')


# ── Predicción individual ──────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():

    # ── JSON (API) ────────────────────────────────────────────────────────
    if request.is_json:
        data = request.get_json()
        try:
            features = [data[f] for f in FEATURE_NAMES]
            X = np.array(features, dtype=float).reshape(1, -1)
            X_scaled = scaler.transform(X)
            model = seleccionar_modelo(data.get('model', 'logreg'))
            pred  = int(model.predict(X_scaled)[0])
            prob  = float(model.predict_proba(X_scaled)[0][pred])
            return jsonify({
                'prediction': pred,
                'probability': round(prob, 4),
                'message': 'Enfermedad cardiaca' if pred == 1 else 'Sin enfermedad cardiaca'
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 400

    # ── Formulario HTML ───────────────────────────────────────────────────
    model_type = request.form.get('modelo', 'logreg')
    form_data  = {f: request.form.get(f, '') for f in FEATURE_NAMES}

    try:
        model    = seleccionar_modelo(model_type)
        features = [float(request.form.get(f)) for f in FEATURE_NAMES]
        X        = np.array(features).reshape(1, -1)
        X_scaled = scaler.transform(X)
        pred     = int(model.predict(X_scaled)[0])
        prob     = float(model.predict_proba(X_scaled)[0][pred])
        prob_pct = str(round(prob * 100, 1))
        
        print(f">>> PREDICCION: pred={pred}, prob={prob_pct}, modelo={model_type}")
        
        return render_template('index.html', 
                               pred_individual=pred,
                               prob_individual=prob_pct,
                               tab='individual',
                               modelo=model_type,
                               **form_data)
    except Exception as e:
        import traceback
        print(f">>> ERROR: {e}")
        traceback.print_exc()
        return render_template('index.html', 
                               error=f"Error: {str(e)}",
                               tab='individual', 
                               **form_data)


# ── Predicción por lotes ───────────────────────────────────────────────────
@app.route('/batch', methods=['POST'])
def batch():

    # ── JSON (API) ────────────────────────────────────────────────────────
    if request.is_json or (
        request.content_type and 'application/json' in request.content_type
    ):
        return _batch_json()

    # ── Formulario HTML ───────────────────────────────────────────────────
    file = request.files.get('file')
    if not file or file.filename == '':
        return render_template('index.html',
                               error='⚠️ No se seleccionó ningún archivo CSV.',
                               tab='lotes')

    model_type = request.form.get('modelo_batch', 'logreg')

    try:
        df    = pd.read_csv(file)
        model = seleccionar_modelo(model_type)

        X, y_true, info_msg = extraer_X_y(df)
        X_scaled = scaler.transform(X)
        y_pred   = model.predict(X_scaled)

        if y_true is not None:
            y_true = y_true.astype(float).astype(int)
            y_pred_int = y_pred.astype(int)

            acc     = accuracy_score(y_true, y_pred_int)
            matriz  = confusion_matrix(y_true, y_pred_int).tolist()
            reporte = classification_report(y_true, y_pred_int)
            correctas = int(np.sum(y_true == y_pred_int))
            info_msg += (
                f"\n\nResultados: {len(y_pred)} predicciones | "
                f"{correctas} correctas | Accuracy: {acc:.1%}"
            )
        else:
            matriz  = None
            reporte = None
            pred_0  = int(np.sum(y_pred == 0))
            pred_1  = int(np.sum(y_pred == 1))
            info_msg += (
                f"\n\nTotal predicciones: {len(y_pred)} | "
                f"Sanos (0): {pred_0} | Enfermos (1): {pred_1}"
            )

        info_html = info_msg.replace('\n', '<br>')

        return render_template('index.html',
                               matriz=matriz,
                               reporte=reporte,
                               tab='lotes',
                               info_msg=info_html)

    except Exception as e:
        return render_template('index.html',
                               error=f'⚠️ {str(e)}',
                               tab='lotes')


# ── Batch vía JSON puro (endpoint alternativo) ─────────────────────────────
@app.route('/predict-batch', methods=['POST'])
def predict_batch_route():
    return _batch_json()


def _batch_json():
    file       = request.files.get('file')
    model_type = request.form.get('model', 'logreg')

    if not file:
        return jsonify({'error': 'No se proporcionó archivo'}), 400

    try:
        df       = pd.read_csv(file)
        model    = seleccionar_modelo(model_type)
        X, y_true, info = extraer_X_y(df)
        X_scaled = scaler.transform(X)
        y_pred   = model.predict(X_scaled)

        result = {
            'predictions': y_pred.tolist(),
            'count': len(y_pred),
            'info': info
        }

        if y_true is not None:
            y_true = y_true.astype(float).astype(int)
            result['accuracy']              = round(accuracy_score(y_true, y_pred), 4)
            result['confusion_matrix']      = confusion_matrix(y_true, y_pred).tolist()
            result['classification_report'] = classification_report(y_true, y_pred)
        else:
            result['accuracy']         = None
            result['confusion_matrix'] = None

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    print("Servidor corriendo en http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
