# -*- coding: utf-8 -*-
"""K-Means_Modelo_No_supervisado.ipynb

Inicialmente creado en Colab con Jupyter y continuado en Visual Studio Code

## Importar librerías ##
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

"""## Cargar el DataSet ##"""

df = pd.read_csv("/content/clientes_ecommerce.csv")
df.info()

"""## Preparación de los datos ##"""

numericas = ['edad', 'ingreso_mensual', 'frecuencia_de_compra',
             'avg_spend_per_order', 'dias_ultima_compra']

categoricas = ['genero', 'tipo_de_dispositivo', 'categoria_favorita']

preprocesador = ColumnTransformer([
    ('num', StandardScaler(), numericas),
    ('cat', OneHotEncoder(drop='first'), categoricas)
])

"""## Aplicar clustring ##"""

pipeline = Pipeline([
    ('prep', preprocesador),
    ('kmeans', KMeans(n_clusters=4, random_state=42))
])

pipeline.fit(df)

df['cluster'] = pipeline.named_steps['kmeans'].labels_

"""## Visualizar clustering ##"""

X_preparado = preprocesador.fit_transform(df)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_preparado)
df['pca1'] = X_pca[:, 0]
df['pca2'] = X_pca[:, 1]

plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='pca1', y='pca2', hue='cluster',
                palette='tab10')
plt.title('Visualización de Clusters (PCA)')
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.show()

"""## Establecer método ##"""

inercia = []
K = range(1, 11)

for k in K:
  modelo = Pipeline([
      ('prep', preprocesador),
      ('kmeans', KMeans(n_clusters=k, random_state=42))
  ])
  modelo.fit(df)
  inercia.append(modelo.named_steps['kmeans'].inertia_)
plt.plot(K, inercia, 'bo-')
plt.xlabel('Número de Clusters (K)')
plt.ylabel('Inercia')
plt.title('Método del Codo')
plt.show()

"""## Evaluación del modelo ##"""

score = silhouette_score(X_preparado, df['cluster'])
print(f'Silhouette Score: {score:.3f}')
print("______________________________________________________________")
df.groupby('cluster')[numericas].mean()
