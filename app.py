import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import joblib

# 1. Configuración de pantalla completa (Wide Mode)
st.set_page_config(
    page_title="Dashboard de Precios Energéticos",
    page_icon="📊",
    layout="wide"
)

# --- Estilos generales ---
st.markdown("""
    <style>
        div[data-testid="stMarkdownContainer"] p.main-title {
            text-align: center;
            font-size: 72px !important;
            font-weight: 800;
            line-height: 1.1;
            margin-bottom: 4px;
            padding-top: 10px;
            background: linear-gradient(90deg, #12239e, #007bff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: -1px;
        }
        div[data-testid="stMarkdownContainer"] p.main-subtitle {
            text-align: center;
            font-size: 19px;
            color: #6c757d;
            margin-bottom: 30px;
            font-weight: 400;
        }

        div[data-testid="stMetric"] { text-align: center; }
        div[data-testid="stMetricLabel"] { justify-content: center; }
        div[data-testid="stMetricValue"] { justify-content: center; }

        section[data-testid="stSidebar"] { background-color: #1a1c2e; }
        section[data-testid="stSidebar"] * { color: #e8e9f3 !important; }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            color: #ffffff !important;
            font-weight: 700;
        }
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
            background-color: #262940 !important;
            border-color: #3a3d5c !important;
        }
        section[data-testid="stSidebar"] span[data-baseweb="tag"] {
            background-color: #007bff !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stSlider"] {
            padding-top: 10px;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            background-color: #262940;
            border-radius: 8px;
            padding: 6px 10px;
            margin-bottom: 4px;
        }
    </style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# LISTA DE FEATURES DEL MODELO (según selección RFECV del notebook)
# Orden y nombres exactos usados para entrenar final_modelo_RandomForest
# ----------------------------------------------------
SELECTED_FEATURES = [
    'anio', 'mes', 'var_anual_pct', 'var_mensual_absoluta',
    'promedio_3_meses', 'promedio_60_meses', 'indice_precio_base_2000',
    'es_minimo_historico', 'codigo_producto_NG_IDX', 'regimen_precio_mensual',
    'var_mensual_pct', 'promedio_12_meses', 'volatilidad_12_meses'
]

# Métricas obtenidas en el notebook para el Random Forest Optimizado (conjunto de test)
METRICAS_MODELO = {
    "RMSE": 0.018,
    "MAE": 0.007,
    "R2 Score": 0.989
}

MEJORES_PARAMETROS = {
    'n_estimators': 100,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'max_features': 'sqrt',
    'max_depth': 15,
    'criterion': 'squared_error'
}

# Códigos de producto originales del dataset (solo NG_IDX afecta al modelo, ver nota en el form)
CODIGOS_PRODUCTO = {
    "COAL_ZA": "Carbón (Sudáfrica)",
    "GAS_EU": "Gas Natural (Europa)",
    "GAS_US": "Gas Natural (EE.UU.)",
    "LNG_JP": "Gas Natural Licuado (Japón)",
    "NG_IDX": "Índice de Gas Natural",
    "OIL_AVG": "Petróleo (Promedio)",
    "OIL_BRENT": "Petróleo (Brent)",
    "OIL_DUBAI": "Petróleo (Dubai)",
    "OIL_WTI": "Petróleo (WTI)"
}

# 2. Carga y transformación adaptativa de datos
@st.cache_data
def cargar_datos():
    ruta_drive = '/content/drive/MyDrive/BPA_2026-1/DatasetTP/df_Final.csv'
    df = pd.read_csv(ruta_drive)

    col_test_anio = [c for c in df.columns if c.lower() in ['anio', 'year', 'año']]
    col_test_mes = [c for c in df.columns if c.lower() in ['mes', 'month']]
    col_anio = col_test_anio[0] if col_test_anio else 'anio'
    col_mes = col_test_mes[0] if col_test_mes else 'mes'

    if 'fecha' in df.columns:
        df['fecha'] = pd.to_datetime(df['fecha'])
    elif col_anio in df.columns and col_mes in df.columns:
        df['fecha'] = pd.to_datetime(df[col_anio].astype(str) + '-' + df[col_mes].astype(str) + '-01')
    else:
        df['fecha'] = pd.date_range(start='2000-01-01', periods=len(df), freq='M')

    def calcular_categoria(row):
        col_petroleo = 'tipo_energetico_Petróleo' if 'tipo_energetico_Petróleo' in df.columns else ('tipo_energetico_Petroleo' if 'tipo_energetico_Petroleo' in df.columns else None)
        col_gas = 'tipo_energetico_Gas' if 'tipo_energetico_Gas' in df.columns else ('tipo_energetico_Gas' if 'tipo_energetico_Gas' in df.columns else None)

        if col_petroleo and (row.get(col_petroleo) == 1 or row.get(col_petroleo) == True):
            return "Petróleo"
        elif col_gas and (row.get(col_gas) == 1 or row.get(col_gas) == True):
            return "Gas Natural"
        else:
            return "Carbón"

    df['Categoria_Energetica'] = df.apply(calcular_categoria, axis=1)

    if col_anio in df.columns:
        df['Decada_Historica'] = df[col_anio].apply(lambda x: f"{int(x // 10 * 10)}s")
    else:
        df['Decada_Historica'] = "Otras"

    # Reconstrucción del precio real en USD (el MinMaxScaler no tocó precio_nominal_usd_log)
    if 'precio_nominal_usd_log' in df.columns:
        df['precio_nominal_usd_real'] = np.expm1(df['precio_nominal_usd_log'])
    else:
        df['precio_nominal_usd_real'] = np.nan

    return df

# 3. Carga del modelo Random Forest entrenado
@st.cache_resource
def cargar_modelo():
    ruta_modelo = '/content/drive/MyDrive/BPA_2026-1/DatasetTP/final_modelo_RandomForest.joblib'
    modelo = joblib.load(ruta_modelo)
    return modelo


try:
    df = cargar_datos()

    # Límites reales del precio (para desescalar predicciones del modelo)
    PRECIO_MIN = df['precio_nominal_usd_real'].min()
    PRECIO_MAX = df['precio_nominal_usd_real'].max()

    def desescalar_precio(valor_normalizado):
        """Convierte una predicción del modelo (escala 0-1) a USD reales."""
        return valor_normalizado * (PRECIO_MAX - PRECIO_MIN) + PRECIO_MIN

    # ----------------------------------------------------
    # TÍTULO PRINCIPAL DEL DASHBOARD
    # ----------------------------------------------------
    st.markdown("<p class='main-title'>Dashboard de Precios Energéticos</p>", unsafe_allow_html=True)
    st.markdown("<p class='main-subtitle'>Análisis histórico de commodities: Petróleo, Gas Natural y Carbón</p>", unsafe_allow_html=True)

    # ----------------------------------------------------
    # NAVEGACIÓN ENTRE PÁGINAS
    # ----------------------------------------------------
    st.sidebar.markdown("### 🧭 Navegación")
    pagina = st.sidebar.radio(
        "Navegación",
        options=["📊 Dashboard General", "🤖 Predicción (Random Forest)"],
        label_visibility="collapsed"
    )
    st.sidebar.markdown("---")

    # ----------------------------------------------------
    # 3. BARRA LATERAL (FILTROS DE TU REPORTE) — Comunes a ambas páginas
    # ----------------------------------------------------
    st.sidebar.markdown("### 🔍 Filtros")
    st.sidebar.markdown("---")

    st.sidebar.markdown("**Categoría Energética**")
    opciones_cat = ["Carbón", "Gas Natural", "Petróleo"]
    cat_seleccionadas = st.sidebar.multiselect(
        "Categoría Energética",
        options=opciones_cat,
        default=opciones_cat,
        label_visibility="collapsed"
    )

    min_fecha = df['fecha'].min().date()
    max_fecha = df['fecha'].max().date()

    st.sidebar.markdown("**Rango de Fecha**")
    fecha_inicio, fecha_fin = st.sidebar.slider(
        "Rango de Fecha",
        min_value=min_fecha,
        max_value=max_fecha,
        value=(min_fecha, max_fecha),
        label_visibility="collapsed"
    )

    df_filtrado = df[
        (df['fecha'].dt.date >= fecha_inicio) &
        (df['fecha'].dt.date <= fecha_fin) &
        (df['Categoria_Energetica'].isin(cat_seleccionadas))
    ].sort_values(by='fecha')

    col_precio = 'precio_nominal_usd' if 'precio_nominal_usd' in df_filtrado.columns else ([c for c in df_filtrado.columns if 'precio' in c.lower() and 'log' not in c.lower() and 'real' not in c.lower()][0] if [c for c in df_filtrado.columns if 'precio' in c.lower() and 'log' not in c.lower() and 'real' not in c.lower()] else None)
    col_precio_log = 'precio_nominal_usd_log' if 'precio_nominal_usd_log' in df_filtrado.columns else ([c for c in df_filtrado.columns if 'log' in c.lower()][0] if [c for c in df_filtrado.columns if 'log' in c.lower()] else None)
    col_var_anual = 'var_anual_pct' if 'var_anual_pct' in df_filtrado.columns else ([c for c in df_filtrado.columns if 'var_anual' in c.lower()][0] if [c for c in df_filtrado.columns if 'var_anual' in c.lower()] else None)
    col_var_mensual = 'var_mensual_pct' if 'var_mensual_pct' in df_filtrado.columns else ([c for c in df_filtrado.columns if 'var_mes' in c.lower()][0] if [c for c in df_filtrado.columns if 'var_mes' in c.lower()] else None)

    # ======================================================
    # PÁGINA 1: DASHBOARD GENERAL
    # ======================================================
    if pagina == "📊 Dashboard General":

        # KPIs
        col1, col2, col3 = st.columns(3)

        with col1:
            with st.container(border=True):
                total_obs = len(df_filtrado)
                texto_obs = f"{total_obs/1000:.0f} mil" if total_obs >= 1000 else str(total_obs)
                st.metric(label="Total Observaciones", value=texto_obs)

        with col2:
            with st.container(border=True):
                if col_var_anual and col_var_anual in df_filtrado.columns:
                    var_promedio = df_filtrado[col_var_anual].mean()
                    if abs(var_promedio) < 1.0:
                        var_promedio *= 100
                    st.metric(label="Var Anual Promedio", value=f"{var_promedio:.2f}%")
                else:
                    st.metric(label="Var Anual Promedio", value="N/A")

        with col3:
            with st.container(border=True):
                if col_precio and col_precio in df_filtrado.columns and not df_filtrado.empty:
                    max_precio = df_filtrado[col_precio].max()
                    mes_pico = df_filtrado.loc[df_filtrado[col_precio] == max_precio, 'mes'].iloc[0]
                    st.metric(label="Mes_Mayor_Precio", value=str(int(mes_pico)))
                else:
                    st.metric(label="Mes_Mayor_Precio", value="N/A")

        st.markdown("---")

        # MATRIZ DE GRÁFICOS 2X2
        fila1_col1, fila1_col2 = st.columns(2)

        with fila1_col1:
            with st.container(border=True):
                st.markdown("<p style='font-size:15px; font-weight:bold; text-align:center; margin-bottom:0;'>Trayectoria y Ciclos de Precios: Global (Todos los Energéticos)</p>", unsafe_allow_html=True)
                if col_precio_log and col_precio_log in df_filtrado.columns:
                    df_trayectoria = df_filtrado.groupby('fecha')[col_precio_log].mean().reset_index()
                    fig_linea = px.line(df_trayectoria, x='fecha', y=col_precio_log, template='plotly_white')
                    fig_linea.update_traces(line_color='#007bff', line_width=2)
                    fig_linea.update_layout(margin=dict(l=40, r=20, t=15, b=30), xaxis_title="", yaxis_title=f"Promedio de {col_precio_log}")
                    st.plotly_chart(fig_linea, use_container_width=True)
                else:
                    st.info("No se encontró la columna de precios en escala logarítmica.")

        with fila1_col2:
            with st.container(border=True):
                st.markdown("<p style='font-size:15px; font-weight:bold; text-align:center; margin-bottom:0;'>Volatilidad Promedio por Década (Mercado General)</p>", unsafe_allow_html=True)
                if col_var_anual and col_var_anual in df_filtrado.columns:
                    df_dec = df_filtrado[df_filtrado['Decada_Historica'].isin(['2000s', '2010s', '2020s'])]
                    if not df_dec.empty:
                        v_men_col = col_var_mensual if col_var_mensual else col_var_anual
                        df_agrupado_decada = df_dec.groupby('Decada_Historica').agg(
                            Var_Anual_Promedio=(col_var_anual, 'mean'),
                            Promedio_Var_Mensual=(v_men_col, 'mean')
                        ).reset_index()

                        for col_out in ['Var_Anual_Promedio', 'Promedio_Var_Mensual']:
                            if abs(df_agrupado_decada[col_out].mean()) < 1.0:
                                df_agrupado_decada[col_out] *= 100

                        df_agrupado_decada['orden'] = df_agrupado_decada['Decada_Historica'].map({'2020s': 0, '2000s': 1, '2010s': 2})
                        df_agrupado_decada = df_agrupado_decada.sort_values('orden')

                        fig_barra = go.Figure(data=[
                            go.Bar(name='Var Anual Promedio', x=df_agrupado_decada['Decada_Historica'], y=df_agrupado_decada['Var_Anual_Promedio'], marker_color='#008dfb'),
                            go.Bar(name='Promedio de var_mensual_pct', x=df_agrupado_decada['Decada_Historica'], y=df_agrupado_decada['Promedio_Var_Mensual'], marker_color='#12239e')
                        ])
                        fig_barra.update_layout(barmode='stack', template='plotly_white', margin=dict(l=40, r=20, t=15, b=30), xaxis_title="Decada_Historica", yaxis_title="Var Anual Promedio")
                        st.plotly_chart(fig_barra, use_container_width=True)
                    else:
                        st.info("No hay suficientes datos de las décadas seleccionadas.")

        fila2_col1, fila2_col2 = st.columns(2)

        with fila2_col1:
            with st.container(border=True):
                st.markdown("<p style='font-size:15px; font-weight:bold; text-align:center; margin-bottom:0;'>Convergencia de precios y señales de riesgo - Comparativa Global</p>", unsafe_allow_html=True)
                if 'promedio_3_meses' in df_filtrado.columns and 'promedio_60_meses' in df_filtrado.columns:
                    df_conv = df_filtrado.groupby('fecha').agg(
                        p3=('promedio_3_meses', 'mean'),
                        p60=('promedio_60_meses', 'mean')
                    ).reset_index()

                    fig_convergencia = go.Figure()
                    fig_convergencia.add_trace(go.Scatter(x=df_conv['fecha'], y=df_conv['p3'], name='Promedio de promedio_3_meses', line=dict(color='#ff7f0e', width=2)))
                    fig_convergencia.add_trace(go.Scatter(x=df_conv['fecha'], y=df_conv['p60'], name='Promedio de promedio_60_meses', line=dict(color='#12239e', width=2.5)))
                    fig_convergencia.update_layout(template='plotly_white', margin=dict(l=40, r=20, t=15, b=30), xaxis_title="fecha", yaxis_title="", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                    st.plotly_chart(fig_convergencia, use_container_width=True)
                else:
                    st.info("Asegúrate de incluir las columnas de promedio_3_meses y promedio_60_meses en el CSV.")

        with fila2_col2:
            with st.container(border=True):
                st.markdown("<p style='font-size:15px; font-weight:bold; text-align:center; margin-bottom:0;'>Estacionalidad Mensual: Promedio General</p>", unsafe_allow_html=True)
                if 'mes' in df_filtrado.columns and col_precio_log:
                    df_estacionalidad = df_filtrado.groupby('mes')[col_precio_log].mean().reset_index()

                    fig_estacional = px.line(df_estacionalidad, x='mes', y=col_precio_log, template='plotly_white')
                    fig_estacional.update_traces(line_color='#6f42c1', line_width=3, line_shape='spline')
                    fig_estacional.update_layout(
                        margin=dict(l=40, r=20, t=10, b=30),
                        xaxis=dict(tickmode='array', tickvals=list(range(1, 13))),
                        xaxis_title="mes", yaxis_title=f"Promedio de {col_precio_log}"
                    )
                    st.plotly_chart(fig_estacional, use_container_width=True)

    # ======================================================
    # PÁGINA 2: PREDICCIÓN CON RANDOM FOREST
    # ======================================================
    else:
        st.markdown("<p style='font-size:26px; font-weight:700; margin-top:10px;'>🤖 Predicción de Precios: Random Forest Optimizado</p>", unsafe_allow_html=True)
        st.caption("Modelo entrenado con RandomizedSearchCV sobre 13 variables seleccionadas por RFECV.")

        modelo_cargado = False
        try:
            modelo = cargar_modelo()
            modelo_cargado = True
        except Exception as e:
            st.error(f"No se pudo cargar el modelo desde Google Drive: {e}")
            st.info("Verificá que el archivo 'final_modelo_RandomForest.joblib' exista en la ruta configurada.")

        if modelo_cargado:
            # --------------------------------------------------
            # 1. INDICADORES DEL MODELO (en %)
            # --------------------------------------------------
            st.markdown("#### 📈 Indicadores del Modelo")
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                with st.container(border=True):
                    st.metric("RMSE (test)", f"{METRICAS_MODELO['RMSE']*100:.2f}%")
            with m2:
                with st.container(border=True):
                    st.metric("MAE (test)", f"{METRICAS_MODELO['MAE']*100:.2f}%")
            with m3:
                with st.container(border=True):
                    st.metric("R² Score (test)", f"{METRICAS_MODELO['R2 Score']*100:.2f}%")
            with m4:
                with st.container(border=True):
                    st.metric("N° de Árboles", MEJORES_PARAMETROS['n_estimators'])

            st.caption(
                "El modelo fue entrenado prediciendo `precio_nominal_usd` normalizado (0-1). "
                "RMSE y MAE se expresan como % del rango total de precios históricos. "
                "Todas las predicciones mostradas abajo ya están reconvertidas a dólares reales "
                "usando el precio mínimo y máximo históricos reconstruidos a partir de `precio_nominal_usd_log`."
            )

            # Importancia de features
            with st.container(border=True):
                st.markdown("<p style='font-size:15px; font-weight:bold; text-align:center;'>Importancia de Variables (Random Forest)</p>", unsafe_allow_html=True)
                features_disponibles = [f for f in SELECTED_FEATURES if f in df.columns]
                if hasattr(modelo, 'feature_importances_') and len(features_disponibles) == len(SELECTED_FEATURES):
                    df_importancia = pd.DataFrame({
                        'Variable': SELECTED_FEATURES,
                        'Importancia': modelo.feature_importances_
                    }).sort_values('Importancia', ascending=True)

                    fig_importancia = px.bar(
                        df_importancia, x='Importancia', y='Variable', orientation='h',
                        template='plotly_white', color_discrete_sequence=['#007bff']
                    )
                    fig_importancia.update_layout(margin=dict(l=10, r=20, t=10, b=30), yaxis_title="", xaxis_title="Importancia")
                    st.plotly_chart(fig_importancia, use_container_width=True)
                else:
                    st.warning("No se pudo calcular la importancia de variables (faltan columnas en el dataset).")

            st.markdown("---")

            # --------------------------------------------------
            # 2. GRÁFICO DE PRECIO EN EL TIEMPO POR CATEGORÍA (en USD reales)
            # --------------------------------------------------
            with st.container(border=True):
                st.markdown("<p style='font-size:15px; font-weight:bold; text-align:center;'>Precio de Commodities en el Tiempo, por Categoría (USD)</p>", unsafe_allow_html=True)
                if 'precio_nominal_usd_real' in df_filtrado.columns and not df_filtrado.empty:
                    df_precio_tiempo = df_filtrado.groupby(['fecha', 'Categoria_Energetica'])['precio_nominal_usd_real'].mean().reset_index()
                    fig_precio_cat = px.line(
                        df_precio_tiempo, x='fecha', y='precio_nominal_usd_real', color='Categoria_Energetica',
                        template='plotly_white',
                        color_discrete_map={'Carbón': '#6f42c1', 'Gas Natural': '#ff7f0e', 'Petróleo': '#007bff'}
                    )
                    fig_precio_cat.update_layout(
                        margin=dict(l=40, r=20, t=15, b=30), xaxis_title="",
                        yaxis_title="Precio (USD)",
                        legend_title_text="Categoría"
                    )
                    st.plotly_chart(fig_precio_cat, use_container_width=True)
                else:
                    st.info("No hay datos suficientes para graficar con los filtros actuales.")

            st.markdown("---")

            # --------------------------------------------------
            # 3. TABLA CON PRECIO PREDICHO (en USD reales)
            # --------------------------------------------------
            st.markdown("#### 📋 Tabla de Predicciones")

            features_disponibles = [f for f in SELECTED_FEATURES if f in df_filtrado.columns]
            features_faltantes = [f for f in SELECTED_FEATURES if f not in df_filtrado.columns]

            if features_faltantes:
                st.warning(f"Las siguientes columnas no están en el dataset y no se pudo generar la predicción: {features_faltantes}")
            elif df_filtrado.empty:
                st.info("No hay filas para mostrar con los filtros actuales.")
            else:
                X_pred = df_filtrado[SELECTED_FEATURES].copy()
                df_filtrado = df_filtrado.copy()
                df_filtrado['Precio_Predicho_Normalizado'] = modelo.predict(X_pred)
                df_filtrado['Precio_Predicho_USD'] = df_filtrado['Precio_Predicho_Normalizado'].apply(desescalar_precio)

                columnas_tabla = ['fecha', 'Categoria_Energetica', 'mes', 'anio', 'precio_nominal_usd_real', 'Precio_Predicho_USD']

                st.dataframe(
                    df_filtrado[columnas_tabla]
                        .rename(columns={'precio_nominal_usd_real': 'Precio_Real_USD'})
                        .sort_values('fecha', ascending=False)
                        .style.format({'Precio_Real_USD': '${:,.2f}', 'Precio_Predicho_USD': '${:,.2f}'}),
                    use_container_width=True,
                    height=350
                )

            st.markdown("---")

            # --------------------------------------------------
            # 4. INPUTS PARA PROBAR EL MODELO CON VALORES DE PRUEBA
            # --------------------------------------------------
            st.markdown("#### 🧪 Probar el Modelo con Valores de Entrada")
            st.caption("Ingresá valores de prueba para las variables del modelo y obtené una predicción al instante, en USD.")

            with st.form("form_prediccion_manual"):
                c1, c2, c3 = st.columns(3)

                with c1:
                    in_anio = st.number_input("Año", min_value=1990, max_value=2035, value=int(df['anio'].median()) if 'anio' in df.columns else 2024, step=1)
                    in_mes = st.number_input("Mes", min_value=1, max_value=12, value=int(df['mes'].median()) if 'mes' in df.columns else 6, step=1)
                    in_var_anual = st.number_input("Var Anual (%)", value=float(df['var_anual_pct'].median()) if 'var_anual_pct' in df.columns else 0.0, format="%.4f")
                    in_var_mensual_abs = st.number_input("Var Mensual Absoluta", value=float(df['var_mensual_absoluta'].median()) if 'var_mensual_absoluta' in df.columns else 0.0, format="%.4f")

                with c2:
                    in_prom3 = st.number_input("Promedio 3 Meses", value=float(df['promedio_3_meses'].median()) if 'promedio_3_meses' in df.columns else 0.0, format="%.4f")
                    in_prom60 = st.number_input("Promedio 60 Meses", value=float(df['promedio_60_meses'].median()) if 'promedio_60_meses' in df.columns else 0.0, format="%.4f")
                    in_indice = st.number_input("Índice Precio Base 2000", value=float(df['indice_precio_base_2000'].median()) if 'indice_precio_base_2000' in df.columns else 0.0, format="%.4f")
                    in_var_mensual_pct = st.number_input("Var Mensual (%)", value=float(df['var_mensual_pct'].median()) if 'var_mensual_pct' in df.columns else 0.0, format="%.4f")

                with c3:
                    in_prom12 = st.number_input("Promedio 12 Meses", value=float(df['promedio_12_meses'].median()) if 'promedio_12_meses' in df.columns else 0.0, format="%.4f")
                    in_volatilidad = st.number_input("Volatilidad 12 Meses", value=float(df['volatilidad_12_meses'].median()) if 'volatilidad_12_meses' in df.columns else 0.0, format="%.4f")
                    in_es_minimo = st.selectbox("¿Es mínimo histórico?", options=[0, 1], index=0)
                    in_regimen = st.number_input("Régimen Precio Mensual (código)", min_value=0, max_value=10, value=int(df['regimen_precio_mensual'].median()) if 'regimen_precio_mensual' in df.columns else 0, step=1)

                st.markdown("**Código de Producto**")
                codigo_seleccionado = st.selectbox(
                    "Código de Producto",
                    options=list(CODIGOS_PRODUCTO.keys()),
                    format_func=lambda c: f"{c} — {CODIGOS_PRODUCTO[c]}",
                    label_visibility="collapsed"
                )
                in_ng_idx = 1 if codigo_seleccionado == "NG_IDX" else 0

                with st.expander("ℹ️ ¿Qué significa cada código?"):
                    st.markdown("""
                    | Código | Producto |
                    |---|---|
                    | `COAL_ZA` | Carbón (Sudáfrica) |
                    | `GAS_EU` | Gas Natural (Europa) |
                    | `GAS_US` | Gas Natural (EE.UU.) |
                    | `LNG_JP` | Gas Natural Licuado (Japón) |
                    | `NG_IDX` | Índice de Gas Natural |
                    | `OIL_AVG` | Petróleo (Promedio) |
                    | `OIL_BRENT` | Petróleo (Brent) |
                    | `OIL_DUBAI` | Petróleo (Dubai) |
                    | `OIL_WTI` | Petróleo (WTI) |

                    **Nota:** el proceso de selección de características (RFECV) del modelo solo retuvo
                    `NG_IDX` como variable relevante. Por eso, elegir cualquier código distinto a `NG_IDX`
                    produce el mismo resultado para el modelo — no puede distinguir entre WTI, Brent, carbón, etc.
                    """)

                submitted = st.form_submit_button("🔮 Predecir Precio")

            if submitted:
                nuevo_dato = pd.DataFrame([{
                    'anio': in_anio,
                    'mes': in_mes,
                    'var_anual_pct': in_var_anual,
                    'var_mensual_absoluta': in_var_mensual_abs,
                    'promedio_3_meses': in_prom3,
                    'promedio_60_meses': in_prom60,
                    'indice_precio_base_2000': in_indice,
                    'es_minimo_historico': in_es_minimo,
                    'codigo_producto_NG_IDX': in_ng_idx,
                    'regimen_precio_mensual': in_regimen,
                    'var_mensual_pct': in_var_mensual_pct,
                    'promedio_12_meses': in_prom12,
                    'volatilidad_12_meses': in_volatilidad
                }])[SELECTED_FEATURES]

                prediccion_manual_norm = modelo.predict(nuevo_dato)[0]
                prediccion_manual_usd = desescalar_precio(prediccion_manual_norm)

                st.success(f"**Precio Predicho: ${prediccion_manual_usd:,.2f} USD** (valor normalizado del modelo: {prediccion_manual_norm:.4f})")

except Exception as e:
    st.error(f"Error en el procesamiento del Dashboard: {e}")
