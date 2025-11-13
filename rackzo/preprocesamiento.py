# preprocesamiento_ingredientes.py
import pandas as pd
import re
import spacy
import numpy as np
from sentence_transformers import SentenceTransformer
import umap
import hdbscan
import matplotlib.pyplot as plt
import plotly.express as px

# ======================
# 1 Cargar el dataset
# ======================
df = pd.read_csv("./rackzo/recetas_extraido.csv", sep=",",
                 quotechar='"', engine="python")

# Asegura que haya una columna llamada "ingredientes"
if "ingredientes" not in df.columns:
    raise ValueError(
        "El archivo no contiene una columna llamada 'ingredientes'.")

# ======================
# 2 Cargar modelo SpaCy español
# ======================
try:
    nlp = spacy.load("es_core_news_sm")
except OSError:
    print("Descargando modelo de SpaCy para español...")
    import os
    os.system("python -m spacy download es_core_news_sm")
    nlp = spacy.load("es_core_news_sm")

# ======================
# 3 Función de limpieza + lematización
# ======================


def limpiar_y_lematizar(texto):
    if not isinstance(texto, str):
        return ""
    texto = texto.lower()
    texto = re.sub(r"[^a-záéíóúüñ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    doc = nlp(texto)
    lemas = [tok.lemma_ for tok in doc if not tok.is_stop and len(tok) > 2]
    return " ".join(lemas)


# ======================
# 4 Preprocesar columna de ingredientes
# ======================
print("Lematizando ingredientes...")
df["ingredientes_limpios"] = df["ingredientes"].astype(
    str).apply(limpiar_y_lematizar)

# ======================
# 5 Generar embeddings con modelo multilingüe optimizado
# ======================
print("Generando embeddings con SentenceTransformer...")
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
embeddings = model.encode(df["ingredientes_limpios"].tolist(
), show_progress_bar=True, convert_to_numpy=True)

# ======================
# 6 Reducir dimensionalidad con UMAP
# ======================
print("Reduciendo dimensionalidad con UMAP...")
umap_embeddings = umap.UMAP(
    n_neighbors=15,
    n_components=2,
    min_dist=0.1,
    metric="cosine",
    random_state=42
).fit_transform(embeddings)

# ======================
# 7 Agrupar con HDBSCAN
# ======================
print("Agrupando con HDBSCAN...")
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=5,
    metric="euclidean",
    cluster_selection_method="eom"
)
labels = clusterer.fit_predict(umap_embeddings)
df["cluster"] = labels

# ======================
# 8 Mostrar resumen de clusters
# ======================
print("\nResumen de clusters:")
print(df.groupby("cluster").size())

# Ejemplo: ver las recetas de un cluster
for c in sorted(df["cluster"].unique()):
    if c == -1:
        continue  # -1 son los outliers
    ejemplos = df[df["cluster"] == c]["ingredientes"].head(5).tolist()
    print(f"\n🔸 Cluster {c}:")
    for e in ejemplos:
        print("   •", e)

# ======================
# 9 Graficar clusters
# ======================

# Agregar coordenadas UMAP al DataFrame
df["umap_x"] = umap_embeddings[:, 0]
df["umap_y"] = umap_embeddings[:, 1]

# --- INICIO DE CAMBIOS ---

# Crear figura interactiva
fig = px.scatter(
    df,
    x="umap_x",
    y="umap_y",
    color=df["cluster"].astype(str),
    
    # Usar 'receta' como el título principal del hover
    hover_name="receta",
    
    # Definir qué datos adicionales queremos disponibles
    hover_data={
        "ingredientes": True, # Estará en customdata[0]
        "cluster": True,      # Estará en customdata[1]
        "receta": False,      # Ya se usa en hover_name
        "umap_x": False,     # Ocultar coordenadas
        "umap_y": False      # Ocultar coordenadas
    },
    
    title="Clusters de recetas agrupados por ingredientes",
    color_discrete_sequence=px.colors.qualitative.Set3
    # Quitamos width y height fijos para que se centre y auto-ajuste
)

# Ajustes estéticos y solución al texto cortado
fig.update_traces(
    marker=dict(size=9, opacity=0.8,
                line=dict(width=0.3, color="black")),
    
    # Plantilla HTML para el hover (tooltip)
    # Esto soluciona el texto cortado
    hovertemplate="""
    <b>%{hovertext}</b><br>
    --------------------<br>
    <b>Cluster:</b> %{customdata[1]}<br>
    <b>Ingredientes:</b><br>
    %{customdata[0]}
    <extra></extra>
    """
    # %{hovertext} es 'receta' (definido en hover_name)
    # %{customdata[0]} es 'ingredientes' (primer item en hover_data)
    # %{customdata[1]} es 'cluster' (segundo item en hover_data)
    # <extra></extra> oculta el 'trace'
)

fig.update_layout(
    template="plotly_white",
    legend_title_text="Cluster",
    title_x=0.5, # Centra el título
    
    # Estilo del contenedor del hover para que sea legible
    hoverlabel=dict(
        bgcolor="white",
        font_size=14,
        font_family="Arial",
        align="left"  # Alinea el texto a la izquierda
    ),
    
    # Añadir márgenes para que nada se corte
    margin=dict(l=40, r=40, t=80, b=40)
)


# Mostrar la gráfica
fig.show()