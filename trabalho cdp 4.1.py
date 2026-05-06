import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import math
import textwrap
import seaborn as sns; sns.set()  
from sklearn.model_selection import train_test_split, GridSearchCV


# =============================================================================
# ETAPA 1 : RECOLHA DE DADOS
# =============================================================================
df = pd.read_excel('Dados de 2021 para o trabalho de CDP.xlsx')              

coluna_renda = 'Valor mediano das rendas de novos contratos de arrendamento de alojamentos familiares (€/ m²) por Localização geográfica'
coluna_sup = 'Superfície média útil (m²) dos alojamentos familiares clássicos de residência habitual por Localização geográfica'
coluna_rendim = 'Rendimento Bruto declarado Médio por Agregado Fiscal (€)'
coluna_loc = ' Localização geográfica'

# Não removemos já os municípios sem renda, porque depois queremos prever esses valores
df_original = df.copy()

print(df)

#1. TRATAMENTO DE DADOS OMISSOS
# Primeiro, removemos os agregados.
#Lista de agregados (NUTS I, II e III)
agregados = [
    'Portugal', 'Continente', 'Região Autónoma dos Açores', 'Região Autónoma da Madeira',
    # NUTS II
    'Norte', 'Centro', 'Oeste e Vale do Tejo', 'Grande Lisboa', 'Península de Setúbal', 'Alentejo', 
    'Algarve', 'Região Autónomia dos Açores', 'Região Autónoma da Madeira',
    # NUTS III
    'Alto Minho', 'Cávado', 'Ave', 'Área Metropolitana do Porto', 'Alto Tâmega e Barroso', 
    'Tâmega e Sousa', 'Douro', 'Terras de Trás-os-Montes', 'Região de Aveiro', 'Região de Coimbra',
    'Região de Leiria', 'Viseu Dão Lafões', 'Beira Baixa', 'Beiras e Serra da Estrela', 
    'Oeste', 'Médio Tejo', 'Lezíria do Tejo', 'Grande Lisboa', 'Península de Setúbal',
    'Alentejo Litoral', 'Baixo Alentejo', 'Alto Alentejo', 'Alentejo Central', 'Algarve',
    'Região Autónoma dos Açores', 'Região Autónoma da Madeira'
]

df_municipios = df[~df[coluna_loc].isin(agregados)]
print(df_municipios.shape)
print(df_municipios[coluna_loc].unique())

# Removemos colunas vazias
cols_drop = [
    'Antiguidade no emprego (%) - Até 6 meses',
    'Antiguidade no emprego (%) - 7 - 11 meses',
    'Antiguidade no emprego (%) - 1 - 4 anos',
    'Antiguidade no emprego (%) - 5 - 9 anos',
    'Antiguidade no emprego (%) - 10 - 14 anos',
    'Antiguidade no emprego (%) - 15 - 19 anos',
    'Antiguidade no emprego (%) - 20 e mais anos'
]
df_municipios = df_municipios.drop(columns=cols_drop)

cols_setores = [
    'Agricultura, produção animal, caça, floresta e pesca (%)',
    'Indústrias extrativas (%)',
    'Indústrias transformadoras (%)',
    'Eletricidade, gás, vapor, água quente e fria e ar frio (%)',
    'Captação, tratamento e distribuição de água; saneamento, gestão de resíduos e despoluição (%)',
    'Construção (%)',
    'Comércio por grosso e a retalho; reparação de veículos automóveis e motociclos (%)',
    'Transportes e armazenagem (%)',
    'Alojamento, restauração e similares (%)',
    'Atividades de informação e de comunicação (%)',
    'Atividades imobiliárias (%)',
    'Atividades de consultoria, científicas, técnicas e similares (%)',
    'Atividades administrativas e dos serviços de apoio (%)',
    'Educação (%)',
    'Atividades de saúde humana e apoio  social (%)',
    'Atividades artísticas, de espetáculos, desportivas e recreativas (%)',
    'Outras atividades de serviços (%)'
    ]

cols_educ = [c for c in df_municipios.columns if c.startswith('Nivel de escolaridade')]
educ_ref = cols_educ[0] # grupo base: Nivel de escolaridade mais elevado completo (%) - Nenhum
setor_ref = cols_setores[0] # grupo base: Agricultura, produção animal, caça, floresta e pesca (%)

#2. DETEÇÃO DE OUTLIERS
# Outliers na renda

rendas_observadas = df_municipios[coluna_renda].dropna()

Q1 = rendas_observadas.quantile(0.25)
Q3 = rendas_observadas.quantile(0.75)

IQR = Q3 - Q1

lower_inner = Q1 - 1.5 * IQR
upper_inner = Q3 + 1.5 * IQR

df_sem_outliers = df_municipios[(df_municipios[coluna_renda] >= lower_inner) & (df_municipios[coluna_renda] <= upper_inner)].copy()

print(f'Linhas iniciais (municípios): {len(df_municipios)}')
print(f'Linhas após remover outliers: {len(df_sem_outliers)}')

outliers_superiores = df_municipios[df_municipios[coluna_renda] > upper_inner]
print('Municípios removidos por serem demasiado caros:')
print(outliers_superiores[coluna_loc].unique())

n_total = len(rendas_observadas)
n_outliers = len(outliers_superiores)
pct_outliers = 100 * n_outliers / n_total
print(f"Total de municípios: {n_total}")
print(f"Número de outliers: {n_outliers}")
print(f"Percentagem de outliers: {pct_outliers:.2f}%")

print("\nComo os outliers incluem municípios com relevância económica para o estudo, os outliers não serão removidos.")
  
# Outliers no rendimento
rendim_observado = df_municipios[coluna_rendim].dropna()

Q1_rendim = rendim_observado.quantile(0.25)
Q3_rendim = rendim_observado.quantile(0.75)
IQR_rendim = Q3_rendim - Q1_rendim

lower_inner_rendim = Q1_rendim - 1.5 * IQR_rendim
upper_inner_rendim = Q3_rendim + 1.5 * IQR_rendim

outliers_rendim_superiores = df_municipios[df_municipios[coluna_rendim] > upper_inner_rendim]
outliers_rendim_inferiores = df_municipios[df_municipios[coluna_rendim] < lower_inner_rendim]

n_total_rendim = len(rendim_observado)
n_outliers_rendim = len(outliers_rendim_superiores) + len(outliers_rendim_inferiores)
pct_outliers_rendim = 100 * n_outliers_rendim / n_total_rendim

print("\nOutliers no rendimento:")
print(f"Limite inferior: {lower_inner_rendim:.2f}")
print(f"Limite superior: {upper_inner_rendim:.2f}")
print(f"Total de municípios com rendimento observado: {n_total_rendim}")
print(f"Número de outliers no rendimento: {n_outliers_rendim}")
print(f"Percentagem de outliers no rendimento: {pct_outliers_rendim:.2f}%")

print("\nMunicípios com rendimento muito baixo:")
print(outliers_rendim_inferiores[coluna_loc].unique())

print("\nMunicípios com rendimento muito alto:")
print(outliers_rendim_superiores[coluna_loc].unique())

print("\nComo estes municípios podem representar realidades socioeconómicas relevantes, os outliers do rendimento não serão removidos.")

#3. LOGARITMIZAÇÃO E TRATAMENTO DE VARIÁVEIS
df_municipios[coluna_rendim] = df_municipios[coluna_rendim]*(1/1000)
novo_nome_rendim = 'Rendimento Bruto declarado Médio por Agregado Fiscal (milhares €)'
df_municipios = df_municipios.rename(columns={coluna_rendim: novo_nome_rendim})
coluna_rendim = novo_nome_rendim

# logaritmizam-se variáveis com maior assimetria
df_municipios['log_renda'] = np.log1p(df_municipios[coluna_renda])
df_municipios['log_rendim'] = np.log1p(df_municipios[coluna_rendim])

#sns.histplot(df_municipios[coluna_rendim], kde=True)
#plt.title("Antes do log")
#plt.show()

#sns.histplot(np.log1p(df_municipios[coluna_rendim]), kde=True)
#plt.title("Depois do log")
#plt.show()

log_cols = [
    'Total de empresas (Nº)',
    'População residente (Nº)',
    'População ativa (Nº)',
    'Densidade populacional (N.º/ km²)'
]

for col in log_cols:
    df_municipios[col] = np.log1p(df_municipios[col])

novo_nome_emp = 'Total de empresas (Log)'
df_municipios = df_municipios.rename(columns={'Total de empresas (Nº)': novo_nome_emp})

novo_nome_res = 'População residente (Log)'
df_municipios = df_municipios.rename(columns={'População residente (Nº)': novo_nome_res})

novo_nome_at = 'População ativa (Log)'
df_municipios = df_municipios.rename(columns={'População ativa (Nº)': novo_nome_at})

novo_nome_at = 'Densidade populacional (Log)'
df_municipios = df_municipios.rename(columns={'Densidade populacional (N.º/ km²)': novo_nome_at})

# Separar municípios com e sem valor observado de renda
df_municipios_com_renda = df_municipios[df_municipios[coluna_renda].notna()].copy()
df_municipios_sem_renda = df_municipios[df_municipios[coluna_renda].isna()].copy()

print(f"\nMunicípios com renda observada: {len(df_municipios_com_renda)}")
print(f"Municípios sem renda observada: {len(df_municipios_sem_renda)}\n")

# MODELO 1 - explicar renda
X_renda = df_municipios_com_renda.drop(
    columns=[coluna_renda, coluna_rendim, educ_ref, setor_ref, 'log_renda', 'log_rendim'],
    errors='ignore'
).copy()

Y_renda = df_municipios_com_renda[coluna_renda].copy()
Y_renda_log = df_municipios_com_renda['log_renda'].copy()


# MODELO 2 - explicar rendimento
X_rendim = df_municipios.drop(
    columns=[coluna_renda, coluna_rendim, coluna_sup, educ_ref, setor_ref, 'log_renda', 'log_rendim'],
    errors='ignore'
).copy()

Y_rendim = df_municipios[coluna_rendim].copy()
Y_rendim_log = df_municipios['log_rendim'].copy()


print('X_renda:', X_renda.shape)
print('Y_renda:', Y_renda.shape)
print('X_rendim:', X_rendim.shape)
print('Y_rendim:', Y_rendim.shape)

print(Y_renda, Y_rendim)
print(Y_renda_log, Y_rendim_log)

# =============================================================================
# ETAPA 2 : ANÁLISE EXPLORATÓRIA DE DADOS
# =============================================================================

#1. ESTATÍSTICAS DESCRITIVAS
print('====== Estatística descritiva ======')
print(f'\nVariável: {coluna_renda}\n')

print(f'Média:           {Y_renda.mean():.4f}')
print(f'Mediana:         {Y_renda.median():.4f}')
print(f'Desvio-padrão:   {Y_renda.std():.4f}')
print(f'Variância:       {Y_renda.var():.4f}')
print(f'Mínimo:          {Y_renda.min():.4f}')
print(f'Q1:              {Y_renda.quantile(0.25):.4f}')
print(f'Q3:              {Y_renda.quantile(0.75):.4f}')
print(f'Máximo:          {Y_renda.max():.4f}')
print(f'Skewness:        {Y_renda.skew():.4f}')
print(f'Kurtosis:        {Y_renda.kurt():.4f}')

print(f'\nVariável: {coluna_rendim}\n')

print(f'Média:           {Y_rendim.mean():.4f}')
print(f'Mediana:         {Y_rendim.median():.4f}')
print(f'Desvio-padrão:   {Y_rendim.std():.4f}')
print(f'Variância:       {Y_rendim.var():.4f}')
print(f'Mínimo:          {Y_rendim.min():.4f}')
print(f'Q1:              {Y_rendim.quantile(0.25):.4f}')
print(f'Q3:              {Y_rendim.quantile(0.75):.4f}')
print(f'Máximo:          {Y_rendim.max():.4f}')
print(f'Skewness:        {Y_rendim.skew():.4f}')
print(f'Kurtosis:        {Y_rendim.kurt():.4f}')

#2. GRÁFICOS

# Histograma da renda
plt.figure(figsize=(8,5))
sns.histplot(Y_renda, kde = True, bins = 20, color='skyblue')
plt.title('Distribuição da Renda (€/m²)')
plt.xlabel('Renda')
plt.ylabel('Frequência')
plt.show()

# Histograma do rendimento
plt.figure(figsize=(8,5))
sns.histplot(Y_rendim, kde = True, bins = 20, color = 'salmon')
plt.title('Distribuição do Rendimento Bruto Médio (milhares €)')
plt.xlabel('Rendimento')
plt.ylabel('Frequência')
plt.show()

# Histograma da log renda
plt.figure(figsize=(8,5))
sns.histplot(Y_renda_log, kde = True, bins = 20, color='skyblue')
plt.title('Distribuição da Log_Renda')
plt.xlabel('Renda')
plt.ylabel('Frequência')
plt.show()

# Histograma do log rendimento
plt.figure(figsize=(8,5))
sns.histplot(Y_rendim_log, kde = True, bins = 20, color = 'salmon')
plt.title('Distribuição do Log_Rendimento')
plt.xlabel('Rendimento')
plt.ylabel('Frequência')
plt.show()

# Boxplot da renda
plt.figure(figsize=(10,8))
sns.boxplot(y=Y_renda, color='lightgreen')
plt.title('Boxplot da Renda')
plt.show()

# Boxplot da log renda
plt.figure(figsize=(10,8))
sns.boxplot(y=Y_renda_log, color='lightgreen')
plt.title('Boxplot da Log_Renda')
plt.show()

# Boxplot do rendimento
plt.figure(figsize=(10,8))
sns.boxplot(y=Y_rendim, color='lightcoral')
plt.title('Boxplot do Rendimento')
plt.show()

# Boxplot do log rendimento
plt.figure(figsize=(10,8))
sns.boxplot(y=Y_rendim_log, color='lightcoral')
plt.title('Boxplot do Log_Rendimento')
plt.show()

# Diagrama de dispersão
plt.scatter(X_renda[coluna_sup], Y_renda)
plt.title(f'Diagrama de dispersão entre \n {coluna_renda}(Y) e \n {coluna_sup}(X)')
plt.show()

plt.scatter(X_renda[coluna_sup], Y_renda_log)
plt.title(f'Diagrama de dispersão entre \n {coluna_renda}(Y) e \n {coluna_sup}(X)')
plt.show()

#3. CORRELAÇÃO

exclude = set([coluna_loc, coluna_renda, coluna_rendim, educ_ref, setor_ref])
cols_cont = [col for col in df_municipios.columns if col not in exclude]
corr = df_municipios[cols_cont].corr(numeric_only=True)

nomes_curto = {
    coluna_renda: "Renda\n(€/m²)",
    coluna_sup: "Superfície\n(m²)",
    coluna_rendim: "Rendimento\nmédio (€)"
}

labels = [nomes_curto.get(col, textwrap.fill(col, 27)) for col in corr.columns]

plt.figure(figsize=(20, 18))

ax = sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    square=True,
    xticklabels=labels,
    yticklabels=labels,
    annot_kws={"size": 15}
)

plt.title("Matriz de Correlação", fontsize=24)
plt.xticks(rotation=90, ha="center", fontsize=10)
plt.yticks(rotation=0, fontsize=10)
plt.tight_layout()
plt.show()

# =============================================================================
# ETAPA 3 : MODELO NÃO SUPERVISIONADO
# =============================================================================
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# CLUSTERING SEM PCA
def clustering_sem_pca(X, df_original, nome_analise, max_k=8):
    """
    Faz clustering com KMeans usando diretamente todas as variáveis explicativas,
    sem redução de dimensionalidade por PCA.
    """
    municipios = df_original[coluna_loc].copy()

    # Retirar coluna geográfica e manter apenas variáveis numéricas
    X_f = X.drop(columns=[coluna_loc], errors='ignore').copy()
    X_f = X_f.select_dtypes(include=[np.number])

    # Standardização
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_f)

    inertia = []
    sil = []

    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(X_scaled)

        inertia.append((k, model.inertia_))
        sil.append((k, silhouette_score(X_scaled, labels)))

    inertia_df = pd.DataFrame(inertia, columns=['k', 'inertia'])
    sil_df = pd.DataFrame(sil, columns=['k', 'silhouette'])

    plt.figure(figsize=(8, 4))
    plt.plot(inertia_df['k'], inertia_df['inertia'], marker='o')
    plt.xticks(inertia_df['k'])
    plt.xlabel('Número de clusters')
    plt.ylabel('Inertia')
    plt.title(f'Método do Cotovelo - {nome_analise}')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 4))
    plt.plot(sil_df['k'], sil_df['silhouette'], marker='o', color='darkorange')
    plt.xticks(sil_df['k'])
    plt.xlabel('Número de clusters')
    plt.ylabel('Silhouette')
    plt.title(f'Coeficiente de Silhueta - {nome_analise}')
    plt.tight_layout()
    plt.show()

    best_k = sil_df.loc[sil_df['silhouette'].idxmax(), 'k']
    print(f"\nMelhor número de clusters segundo a silhueta: {best_k}")

    modelo_final = KMeans(n_clusters=int(best_k), random_state=42, n_init=20)
    labels_finais = modelo_final.fit_predict(X_scaled)

    df_cluster = X_f.copy()
    df_cluster['Município'] = municipios.values
    df_cluster['Cluster'] = labels_finais

    print("\nNúmero de municípios por cluster:")
    print(df_cluster['Cluster'].value_counts().sort_index())

    print("\nMédias por cluster:")
    print(df_cluster.groupby('Cluster').mean(numeric_only=True))
    
    # Boxplots das variáveis explicativas que mais diferenciam os clusters
    cols_num = df_cluster.select_dtypes(include=[np.number]).columns.tolist()
    cols_num = [
        col for col in cols_num
        if col not in ['Cluster', 'Dim1_visual', 'Dim2_visual']
        ]

    medias = df_cluster.groupby('Cluster')[cols_num].mean()
    
    diferencas = medias.max() - medias.min()
    variaveis_top = diferencas.sort_values(ascending=False).head(8).index.tolist()

    n_cols = 3
    n_rows = math.ceil(len(variaveis_top) / n_cols)
    
    plt.figure(figsize=(6 * n_cols, 5 * n_rows), dpi=300)
    
    for i, col in enumerate(variaveis_top):
        plt.subplot(n_rows, n_cols, i + 1)
        sns.boxplot(
            x='Cluster',
            y=col,
            data=df_cluster,
            palette='tab10'
            )
        plt.title(f'{textwrap.fill(col, 35)} por Cluster')
        plt.xlabel('Cluster')
        plt.ylabel('Valor')

    plt.suptitle(
        f'Boxplots das variáveis explicativas por Cluster - {nome_analise}',
        fontsize=16,
        y=1.02
        )

    plt.tight_layout()
    plt.show()

    print("\nVariáveis explicativas que mais diferenciam os clusters:")
    print(variaveis_top)
    print('\n')

    """
    # PCA apenas para visualização 2D, não para criar os clusters
    pca_vis = PCA(n_components=2)
    X_vis = pca_vis.fit_transform(X_scaled)

    df_cluster['Dim1_visual'] = X_vis[:, 0]
    df_cluster['Dim2_visual'] = X_vis[:, 1]

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df_cluster,
        x='Dim1_visual',
        y='Dim2_visual',
        hue='Cluster',
        palette='tab10',
        s=70
    )
    plt.title(f'Clusters dos municípios sem PCA - {nome_analise}')
    plt.tight_layout()
    plt.show()
    """
    return df_cluster, modelo_final, scaler

df_cluster_renda_sem_pca, modelo_cluster_renda_sem_pca, scaler_cluster_renda_sem_pca = clustering_sem_pca(
    X_renda,
    df_municipios_com_renda,
    "Clustering sem PCA - Renda"
)

df_cluster_rendim_sem_pca, modelo_cluster_rendim_sem_pca, scaler_cluster_rendim_sem_pca = clustering_sem_pca(
    X_rendim,
    df_municipios,
    "Clustering sem PCA - Rendimento"
)

dr_0 = df_cluster_renda_sem_pca[df_cluster_renda_sem_pca['Cluster'] == 0]
dr_1 = df_cluster_renda_sem_pca[df_cluster_renda_sem_pca['Cluster'] == 1]


# CLUSTERING COM PCA
def clustering_com_pca(X, df_original, nome_analise, variancia=0.75, max_k=8):
    """
    Faz clustering com KMeans usando PCA sobre as variáveis explicativas.
    """
    # 1. Guardar nomes dos municípios
    municipios = df_original[coluna_loc].copy()

    # 2. Retirar coluna geográfica
    X_f = X.drop(columns=[coluna_loc], errors='ignore').copy()

    # 3. Standardização
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_f)

    # 4. PCA completo para escolher nº de componentes
    pca_full = PCA()
    pca_full.fit(X_scaled)
    var_acum = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = np.argmax(var_acum >= variancia) + 1

    print(f"Número de componentes usadas no clustering: {n_comp}")
    print(f"Variância explicada acumulada: {var_acum[n_comp-1]*100:.2f}% \n")

    # 5. PCA final
    pca = PCA(n_components=n_comp)
    X_pca = pca.fit_transform(X_scaled)

    # 6. Escolha do número de clusters
    inertia = []
    sil = []

    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(X_pca)

        inertia.append((k, model.inertia_))
        sil.append((k, silhouette_score(X_pca, labels)))

    inertia_df = pd.DataFrame(inertia, columns=['k', 'inertia'])
    sil_df = pd.DataFrame(sil, columns=['k', 'silhouette'])

    # 7. Gráficos de apoio
    plt.figure(figsize=(8, 4))
    plt.plot(inertia_df['k'], inertia_df['inertia'], marker='o')
    plt.xticks(inertia_df['k'])
    plt.xlabel('Número de clusters')
    plt.ylabel('Inertia')
    plt.title(f'Método do Cotovelo - {nome_analise}')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 4))
    plt.plot(sil_df['k'], sil_df['silhouette'], marker='o', color='darkorange')
    plt.xticks(sil_df['k'])
    plt.xlabel('Número de clusters')
    plt.ylabel('Silhouette')
    plt.title(f'Coeficiente de Silhueta - {nome_analise}')
    plt.tight_layout()
    plt.show()

    # 8. Escolha automática pelo maior silhouette
    best_k = sil_df.loc[sil_df['silhouette'].idxmax(), 'k']
    print(f"\n Melhor número de clusters segundo a silhueta: {best_k}")

    # 9. Modelo final
    modelo_final = KMeans(n_clusters=int(best_k), random_state=42, n_init=20)
    labels_finais = modelo_final.fit_predict(X_pca)

    # 10. DataFrame final
    df_cluster = pd.DataFrame(X_f.copy())
    df_cluster['Município'] = municipios.values
    df_cluster['Cluster'] = labels_finais

    # Coordenadas PCA para visualizar
    df_cluster['PC1'] = X_pca[:, 0]
    df_cluster['PC2'] = X_pca[:, 1]
    df_cluster['PC3'] = X_pca[:, 2]
    
    # Guardar todas as componentes principais encontradas
    pc_cols = []

    for i in range(n_comp):
        col_pc = f'PC{i+1}'
        df_cluster[col_pc] = X_pca[:, i]
        pc_cols.append(col_pc)

    # Boxplots das componentes principais
    df_pca_long = df_cluster.melt(
        id_vars=['Município', 'Cluster'],
        value_vars=pc_cols,
        var_name='Componente Principal',
        value_name='Score'
        )

    plt.figure(figsize=(10, 5))
    sns.boxplot(
        data=df_pca_long,
        x='Componente Principal',
        y='Score',
        color='lightblue'
        )
    plt.title(f'Boxplots dos Scores das Componentes Principais - {nome_analise}')
    plt.xlabel('Componente Principal')
    plt.ylabel('Score')
    plt.tight_layout()
    plt.show()

    n_cols = 3
    n_rows = math.ceil(len(pc_cols) / n_cols)

    plt.figure(figsize=(6 * n_cols, 5 * n_rows), dpi=300)

    for i, col in enumerate(pc_cols):
        plt.subplot(n_rows, n_cols, i + 1)
        sns.boxplot(
            x='Cluster',
            y=col,
            data=df_cluster,
            palette='tab10'
            )
        plt.title(f'{col} por Cluster')
        plt.xlabel('Cluster')
        plt.ylabel('Score')

    plt.suptitle(
        f'Boxplots dos Scores das Componentes Principais por Cluster - {nome_analise}',
        fontsize=16,
        y=1.02
        )

    plt.tight_layout()
    plt.show()


    print("\nNúmero de municípios por cluster:")
    print(df_cluster['Cluster'].value_counts().sort_index())

    print("\nMédias por cluster:")
    print(df_cluster.groupby('Cluster').mean(numeric_only=True))

    # 11. Visualização dos clusters nas duas primeiras componentes
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df_cluster, x='PC1', y='PC2', hue='Cluster', palette='tab10', s=70)
    plt.title(f'Clusters dos municípios - {nome_analise}')
    plt.tight_layout()
    plt.show()

    return df_cluster, modelo_final, pca, scaler, pc_cols

df_cluster_renda, modelo_cluster_renda, pca_renda, scaler_renda, pc_cols_renda = clustering_com_pca(
    X_renda,
    df_municipios_com_renda,
    "Clustering com PCA - Renda"
)

df_cluster_rendim, modelo_cluster_rendim, pca_rendim, scaler_rendim, pc_cols_rendim = clustering_com_pca(
    X_rendim,
    df_municipios,
    "Clustering com PCA - Rendimento"
)

print(df_cluster_renda[['Município', 'Cluster']].sort_values('Cluster').to_string(index=False))
print('\n')
dr_0 = df_cluster_renda[df_cluster_renda['Cluster'] == 0]
dr_1 = df_cluster_renda[df_cluster_renda['Cluster'] == 1]

# Caracterização dos clusters com base nas médias de algumas das variáveis explicativas
print(df_cluster_renda.groupby('Cluster')[[coluna_sup, 'Densidade populacional (Log)', 'Nivel de escolaridade mais elevado completo (%) - Ensino superior']].mean())
print('\n')

print(df_cluster_rendim[['Município', 'Cluster']].sort_values('Cluster').to_string(index=False))
print('\n')
dm_0 = df_cluster_rendim[df_cluster_rendim['Cluster'] == 0]
dm_1 = df_cluster_rendim[df_cluster_rendim['Cluster'] == 1]

# Caracterização dos clusters com base nas médias de algumas das variáveis explicativas
print(df_cluster_rendim.groupby('Cluster')[['Atividades de consultoria, científicas, técnicas e similares (%)', 'Densidade populacional (Log)', 'Nivel de escolaridade mais elevado completo (%) - Ensino superior']].mean())
print('\n')

# =============================================================================
# ETAPA 4: MODELOS SUPERVISIONADOS (RENDA E RENDIMENTO)
# =============================================================================
from sklearn.svm import LinearSVR
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.inspection import permutation_importance

#------------------------------------------------------------------------------
# TODOS OS MUNICÍPIOS
#------------------------------------------------------------------------------

def treinar_e_comparar(X, y, nome_target):
    """
    Treina OLS, Random Forest e Linear SVR, compara métricas e
    devolve também os objetos necessários para análise posterior.
    """
    # 1. Limpeza de colunas geográficas para o treino
    cols_remover = [coluna_loc]
    X_f = X.drop(columns=cols_remover, errors='ignore')

    # 2. Divisão treino/teste
    X_train, X_test, y_train, y_test = train_test_split(
        X_f, y, test_size=0.15, random_state=42
    )
    
    scaler = StandardScaler()

    X_train = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_f.columns,
       )

    X_test = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_f.columns,
        index=y_test.index
        )

    # 3.1. Modelos Lineares
    model_ols = LinearRegression()
    
    grid_lsvr = GridSearchCV(
        LinearSVR(random_state=42, max_iter=10000),
        {
            'C': [0.1, 1, 10],
            'epsilon': [0.0, 0.1, 0.5],
            'loss': ['epsilon_insensitive', 'squared_epsilon_insensitive']
        },
        cv=5,
        scoring='r2',
        n_jobs=-1
    )
    
    # 3.2. Modelo Não Linear
    grid_rf = GridSearchCV(
        RandomForestRegressor(random_state=42),
        {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        },
        cv=5,
        scoring='r2',
        n_jobs=-1
    )

    

    # 4. Treino
    model_ols.fit(X_train, y_train)
    grid_rf.fit(X_train, y_train)
    grid_lsvr.fit(X_train, y_train)

    # 5. Modelos finais
    modelos_finais = {
        'OLS': model_ols,
        'R. Forest': grid_rf.best_estimator_,
        'Linear SVR': grid_lsvr.best_estimator_
    }

    # 6. Métricas
    res_metricas = {}
    for nome, mod in modelos_finais.items():
        y_pred_log = mod.predict(X_test)

        y_test_real = np.expm1(y_test)
        y_pred_real = np.expm1(y_pred_log)

        res_metricas[nome] = {
            'R2': r2_score(y_test_real, y_pred_real),
            'MAE': mean_absolute_error(y_test_real, y_pred_real),
            'RMSE': np.sqrt(mean_squared_error(y_test_real, y_pred_real)),
            'MAPE': mean_absolute_percentage_error(y_test_real, y_pred_real) * 100
        }

    # 7. Melhor modelo preditivo
    best_model_name = max(
        res_metricas,
        key=lambda k: (res_metricas[k]['R2'], -res_metricas[k]['RMSE'])
    )
    best_model = modelos_finais[best_model_name]

    # 8. Relatório
    print(f"\n" + "="*80)
    print(f"RELATÓRIO DE PERFORMANCE: PREVISÃO DE {nome_target.upper()} para todos os municípios")
    print("="*80)
    print(f"{'Métrica':<11} | {'OLS':<12} | {'R. Forest':<12} | {'Linear SVR':<12}")
    print("-" * 80)

    for m in ['R2', 'MAE', 'RMSE', 'MAPE']:
        row = f"{m:<11} | "
        for mod in modelos_finais:
            val = res_metricas[mod][m]
            suffix = "%" if m == 'MAPE' else " "
            row += f"{val:<11.4f}{suffix} | "
        print(row)

    print("-" * 80)
    print(f"Melhor modelo com base no R2: {best_model_name}")
    print(f"Melhores Parâmetros RF: {grid_rf.best_params_}")
    print(f"Melhores Parâmetros Linear SVR: {grid_lsvr.best_params_}")
    print("="*80)

    return {
        'metricas': res_metricas,
        'best_model': best_model,
        'best_model_name': best_model_name,
        'modelo_ols': model_ols,
        'X_f': X_f,
        'X_test': X_test,
        'y_test': y_test,
        'scaler': scaler
    }


# EXECUÇÃO PARA RENDA
print("\nProcessando modelos para a RENDA...\n")
resultado_renda = treinar_e_comparar(X_renda, Y_renda_log, "Renda")

# EXECUÇÃO PARA RENDIMENTO
print("\nProcessando modelos para o RENDIMENTO...\n")
resultado_rendim = treinar_e_comparar(X_rendim, Y_rendim_log, "Rendimento")

#------------------------------------------------------------------------------
# MODELOS SUPERVISIONADOS PARA TODOS OS MUNICÍPIOS USANDO COMPONENTES PRINCIPAIS
#------------------------------------------------------------------------------

pc_cols_renda = [col for col in df_cluster_renda.columns if col.startswith('PC')]
pc_cols_rendim = [col for col in df_cluster_rendim.columns if col.startswith('PC')]

X_renda_pca_todos = df_cluster_renda[pc_cols_renda].copy()
X_rendim_pca_todos = df_cluster_rendim[pc_cols_rendim].copy()

print("\nProcessando modelos para a RENDA com PCA...\n")
resultado_renda_pca = treinar_e_comparar(
    X_renda_pca_todos,
    Y_renda_log,
    "Renda com PCA"
)

print("\nProcessando modelos para a RENDIMENTO com PCA...\n")
resultado_rendim_pca = treinar_e_comparar(
    X_rendim_pca_todos,
    Y_rendim_log,
    "Rendimento com PCA"
)

#------------------------------------------------------------------------------
# EXTRAÇÃO DE PREVISÕES POR MUNICÍPIO NA AMOSTRA DE TESTE
#------------------------------------------------------------------------------

def gerar_tabela_previsoes_teste(resultado_modelo, y_real, df_original, nome_alvo, usar_log=True):
    """
    Gera tabela de previsões apenas para a amostra de teste.
    
    resultado_modelo: dicionário devolvido por treinar_e_comparar()
    y_real: variável dependente em escala original (ex.: Y_renda, não Y_renda_log)
    df_original: dataframe original com a coluna dos municípios
    nome_alvo: nome do alvo para a tabela
    usar_log: True se o modelo foi treinado com log(Y)
    """
    X_test = resultado_modelo['X_test']
    modelo = resultado_modelo['best_model']

    # Previsões na escala do modelo
    previsoes = modelo.predict(X_test)

    # Voltar à escala original, se o modelo foi treinado com log(Y)
    if usar_log:
        previsoes = np.expm1(previsoes)

    # Índices da amostra de teste
    idx_test = X_test.index

    # Tabela final apenas com observações de teste
    df_res = pd.DataFrame({
        'Município': df_original.loc[idx_test, coluna_loc].values,
        f'{nome_alvo}_Real': y_real.loc[idx_test].values,
        f'{nome_alvo}_Previsto': np.round(previsoes, 3)
    })

    df_res['Erro_Absoluto'] = np.abs(
        df_res[f'{nome_alvo}_Real'] - df_res[f'{nome_alvo}_Previsto']
    )
    
    df_res['Erro_Relativo_%'] = (
        df_res['Erro_Absoluto'] / df_res[f'{nome_alvo}_Real']
    ) * 100

    df_res['Erro_Relativo_%'] = df_res['Erro_Relativo_%'].round(2)

    return df_res.sort_values(by='Erro_Absoluto')

# 1. Previsões para a amostra de teste - Renda
df_final_renda_teste = gerar_tabela_previsoes_teste(
    resultado_renda,
    Y_renda,
    df_municipios_com_renda,
    "Renda",
    usar_log=True
)

# 2. Previsões para a amostra de teste - Rendimento
df_final_rendim_teste = gerar_tabela_previsoes_teste(
    resultado_rendim,
    Y_rendim,
    df_municipios,
    "Rendimento",
    usar_log=True
)

# --- VISUALIZAÇÃO DOS RESULTADOS ---
print("\n" + "="*80)
print("PREVISÕES NA AMOSTRA DE TESTE SEM PCA: VALOR DAS RENDAS (€/m²)")
print("="*80)
print(df_final_renda_teste.to_string(index=False))

print("\n" + "="*80)
print("PREVISÕES NA AMOSTRA DE TESTE SEM PCA: VALOR DOS RENDIMENTOS (milhares de €)")
print("="*80)
print(df_final_rendim_teste.to_string(index=False))

#------------------------------------------------------------------------------
# EXTRAÇÃO DE PREVISÕES POR MUNICÍPIO NA AMOSTRA DE TESTE - MODELOS COM PCA
#------------------------------------------------------------------------------

df_final_renda_teste_pca = gerar_tabela_previsoes_teste(
    resultado_renda_pca,
    Y_renda,
    df_municipios_com_renda,
    "Renda_PCA",
    usar_log=True
)

df_final_rendim_teste_pca = gerar_tabela_previsoes_teste(
    resultado_rendim_pca,
    Y_rendim,
    df_municipios,
    "Rendimento_PCA",
    usar_log=True
)

print("\n" + "="*80)
print("PREVISÕES NA AMOSTRA DE TESTE COM PCA: VALOR DAS RENDAS (€/m²)")
print("="*80)
print(df_final_renda_teste_pca.to_string(index=False))

print("\n" + "="*80)
print("PREVISÕES NA AMOSTRA DE TESTE COM PCA: VALOR DOS RENDIMENTOS (milhares de €)")
print("="*80)
print(df_final_rendim_teste_pca.to_string(index=False))
"""
# EXPORTAÇÃO
df_final_renda_teste.to_excel('Previsoes_Renda_teste_Municipios.xlsx', index=False)
df_final_rendim_teste.to_excel('Previsoes_Rendimento_teste_Municipios.xlsx', index=False)
df_final_renda_teste_pca.to_excel('Previsoes_Renda_teste_Municipios_PCA.xlsx', index=False)
df_final_rendim_teste_pca.to_excel('Previsoes_Rendimento_teste_Municipios_PCA.xlsx', index=False)

print("\nSucesso! Os ficheiros Excel foram gerados com as previsões dos municipios da amostra de teste.")
"""

# VISUALIZAÇÃO: TOP 5 FATORES QUE MAIS INFLUENCIAM A PREVISÃO DO MELHOR MODELO

def obter_importancia_modelo(resultado):
    """
    Obtém a importância das variáveis de acordo com o melhor modelo:
    - Random Forest: feature_importances_
    - OLS e Linear SVR: coef_
    """
    modelo = resultado['best_model']
    nome_modelo = resultado['best_model_name']
    cols = resultado['X_test'].columns

    if nome_modelo == 'R. Forest':
        importancias = pd.Series(
            modelo.feature_importances_,
            index=cols
        )

        tipo_importancia = 'Importância das variáveis (Feature Importance)'

    elif nome_modelo in ['OLS', 'Linear SVR']:
        coefs = np.ravel(modelo.coef_)

        importancias = pd.Series(
            coefs,
            index=cols
        )

        tipo_importancia = 'Coeficiente do modelo'

    else:
        raise ValueError(f"Modelo não reconhecido: {nome_modelo}")

    return importancias, tipo_importancia


def plot_importancia_previsao(resultado, nome_target):
    """
    Mostra as 5 variáveis mais importantes para a previsão
    no melhor modelo.

    Random Forest: usa feature_importances_
    OLS e Linear SVR: usa coef_
    """
    importancias, tipo_importancia = obter_importancia_modelo(resultado)

    # Para coeficientes, escolhem-se as variáveis pelo valor absoluto
    top5_vars = importancias.abs().nlargest(5).index
    top5 = importancias.loc[top5_vars].sort_values()

    plt.figure(figsize=(10, 6))

    if resultado['best_model_name'] == 'R. Forest':
        top5.plot(kind='barh', color='teal')
    else:
        cores = ['firebrick' if v < 0 else 'teal' for v in top5.values]
        top5.plot(kind='barh', color=cores)
        plt.axvline(0, color='black', linewidth=0.8)

    plt.title(
        f'Top 5 variáveis mais importantes na previsão de {nome_target}\n'
        f'Modelo {resultado["best_model_name"]}'
    )
    plt.xlabel(tipo_importancia)
    plt.tight_layout()
    plt.show()

    print("\n" + "="*80)
    print(f"Top 5 variáveis - {nome_target} - Modelo {resultado['best_model_name']}")
    print("="*80)
    print(top5.sort_values(key=lambda x: x.abs(), ascending=False).to_string())

    return top5.index.tolist()


# TOP 5 FATORES QUE INFLUENCIAM A PREVISÃO DO MELHOR MODELO NA RENDA
top_vars_renda = plot_importancia_previsao(resultado_renda, "Renda")

# TOP 5 FATORES QUE INFLUENCIAM A PREVISÃO DO MELHOR MODELO NA RENDIMENTO
top_vars_rendim = plot_importancia_previsao(resultado_rendim, "Rendimento")

# TOP 5 COMPONENTES PRINCIPAIS QUE INFLUENCIAM A PREVISÃO DO MELHOR MODELO NA RENDA
top_pcs_renda = plot_importancia_previsao(resultado_renda_pca, "Renda com PCA")

# TOP 5 COMPONENTES PRINCIPAIS QUE INFLUENCIAM A PREVISÃO DO MELHOR MODELO NO RENDIMENTO
top_pcs_rendim = plot_importancia_previsao(resultado_rendim_pca, "Rendimento com PCA")

def mostrar_variaveis_mais_importantes_por_pc_todos(pca, X_original, pc_cols, pcs_importantes, nome_analise):
    """
    Mostra quais variáveis originais mais contribuem para as PCs importantes
    nos modelos aplicados a todos os municípios.
    """
    X_f = X_original.drop(columns=[coluna_loc], errors='ignore').copy()

    loadings = pd.DataFrame(
        pca.components_.T,
        index=X_f.columns,
        columns=pc_cols
    )

    print("\n" + "="*80)
    print(f"Interpretação das PCs mais importantes - {nome_analise}")
    print("="*80)

    for pc in pcs_importantes:
        if pc not in loadings.columns:
            continue

        top_variaveis = loadings[pc].abs().sort_values(ascending=False).head(10).index

        df_top = pd.DataFrame({
            'Variavel': top_variaveis,
            'Loading': loadings.loc[top_variaveis, pc],
            'Loading_abs': loadings.loc[top_variaveis, pc].abs()
        }).sort_values('Loading_abs', ascending=False)

        print(f"\n{pc} - variáveis que mais contribuem:")
        print(df_top.to_string(index=False))

mostrar_variaveis_mais_importantes_por_pc_todos(
    pca_renda,
    X_renda,
    pc_cols_renda,
    top_pcs_renda,
    "Renda com PCA - Todos os municípios"
)

mostrar_variaveis_mais_importantes_por_pc_todos(
    pca_rendim,
    X_rendim,
    pc_cols_rendim,
    top_pcs_rendim,
    "Rendimento com PCA - Todos os municípios"
)


"""
def plot_coeficientes_ols_variaveis_top(resultado, variaveis_top, nome_target):
   
    Mostra os coeficientes OLS das variáveis que foram mais importantes
    na previsão, para facilitar a interpretação económica.
    
    coefs = pd.Series(
        resultado['modelo_ols'].coef_,
        index=resultado['X_f'].columns
    )

    coefs_top = coefs[variaveis_top].sort_values()

    plt.figure(figsize=(10, 6))
    coefs_top.plot(kind='barh', color='darkorange')
    plt.title(f'Coeficientes OLS das variáveis mais relevantes para {nome_target}')
    plt.xlabel('Coeficiente OLS')
    plt.tight_layout()
    plt.show()

    print(f"\nCoeficientes OLS para interpretação económica de {nome_target}:")
    print(coefs_top)

# COEFICIENTES TOP 10 FATORES QUE INFLUENCIAM A PREVISÃO DO MELHOR MODELO NA RENDA
plot_coeficientes_ols_variaveis_top(resultado_renda, top_vars_renda, "Renda")

# COEFICIENTES TOP 10 FATORES QUE INFLUENCIAM A PREVISÃO DO MELHOR MODELO NA RENDIMENTO
plot_coeficientes_ols_variaveis_top(resultado_rendim, top_vars_rendim, "Rendimento")
"""

#------------------------------------------------------------------------------
# CLUSTERS
#------------------------------------------------------------------------------

def treinar_e_comparar_cluster(X, y, nome_target, cluster_id):
    """
    Treina OLS, Random Forest e Linear SVR dentro de um cluster específico.
    """
    X_f = X.drop(columns=[coluna_loc], errors='ignore').copy()
    
    n_obs = len(X_f)

    X_train, X_test, y_train, y_test = train_test_split(
        X_f, y, test_size=0.15, random_state=42
    )
    
    scaler = StandardScaler()

    X_train = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_f.columns,
        index=y_train.index
       )

    X_test = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_f.columns,
        index=y_test.index
        )
     
    model_ols = LinearRegression()

    grid_rf = GridSearchCV(
        RandomForestRegressor(random_state=42),
        {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        },
        cv=5,
        scoring='r2',
        n_jobs=-1
    )

    grid_lsvr = GridSearchCV(
        LinearSVR(random_state=42, max_iter=10000),
        {
            'C': [0.1, 1, 10],
            'epsilon': [0.0, 0.1, 0.5],
            'loss': ['epsilon_insensitive', 'squared_epsilon_insensitive']
        },
        cv=5,
        scoring='r2',
        n_jobs=-1
    )

    model_ols.fit(X_train, y_train)
    grid_rf.fit(X_train, y_train)
    grid_lsvr.fit(X_train, y_train)

    modelos = {
        'OLS': model_ols,
        'R. Forest': grid_rf.best_estimator_,
        'Linear SVR': grid_lsvr.best_estimator_
    }

    metricas = {}

    for nome_modelo, modelo in modelos.items():
        y_pred_log = modelo.predict(X_test)

        y_test_real = np.expm1(y_test)
        y_pred_real = np.expm1(y_pred_log)

        metricas[nome_modelo] = {
            'Cluster': cluster_id,
            'Target': nome_target,
            'N_obs': n_obs,
            'R2': r2_score(y_test_real, y_pred_real),
            'MAE': mean_absolute_error(y_test_real, y_pred_real),
            'RMSE': np.sqrt(mean_squared_error(y_test_real, y_pred_real)),
            'MAPE': mean_absolute_percentage_error(y_test_real, y_pred_real) * 100
        }

    melhor_modelo_nome = max(
        metricas,
        key=lambda k: (metricas[k]['R2'], -metricas[k]['RMSE'])
        )
    melhor_modelo = modelos[melhor_modelo_nome]

    print(f"\n" + "="*80)
    print(f"RELATÓRIO DE PERFORMANCE: PREVISÃO DE {nome_target.upper()} para Cluster {cluster_id}")
    print("="*80)
    print(f"{'Métrica':<11} | {'OLS':<12} | {'R. Forest':<12} | {'Linear SVR':<12}")
    print("-" * 80)

    for m in ['R2', 'MAE', 'RMSE', 'MAPE']:
        row = f"{m:<11} | "
        for mod in modelos:
            val = metricas[mod][m]
            suffix = "%" if m == 'MAPE' else " "
            row += f"{val:<11.4f}{suffix} | "
        print(row)

    print("-" * 80)
    print(f"Melhor modelo com base no R2: {melhor_modelo_nome}")
    print(f"Melhores Parâmetros RF: {grid_rf.best_params_}")
    print(f"Melhores Parâmetros Linear SVR: {grid_lsvr.best_params_}")
    print("="*80)

    return {
        'cluster': cluster_id,
        'metricas': metricas,
        'modelos': modelos,
        'best_model': melhor_modelo,
        'best_model_name': melhor_modelo_nome,
        'modelo_ols': model_ols,
        'X_test': X_test,
        'y_test': y_test,
        'X_f': X_f,
        'scaler': scaler
    }



def treinar_modelos_por_cluster(X, y, df_cluster, nome_target):
    """
    Aplica os modelos supervisionados separadamente a cada cluster.
    """
    resultados = []
    modelos_por_cluster = {}

    for cluster_id in sorted(df_cluster['Cluster'].unique()):
        idx_cluster = df_cluster[df_cluster['Cluster'] == cluster_id].index

        X_cluster = X.loc[idx_cluster].copy()
        y_cluster = y.loc[idx_cluster].copy()

        resultado = treinar_e_comparar_cluster(
            X_cluster,
            y_cluster,
            nome_target,
            cluster_id
        )

        if resultado is not None:
            modelos_por_cluster[cluster_id] = resultado

            for nome_modelo, metricas in resultado['metricas'].items():
                linha = metricas.copy()
                linha['Modelo'] = nome_modelo
                resultados.append(linha)

    df_resultados = pd.DataFrame(resultados)

    if not df_resultados.empty:
        df_resultados = df_resultados[
            ['Target', 'Cluster', 'N_obs', 'Modelo', 'R2', 'MAE', 'RMSE', 'MAPE']
        ]

    return df_resultados, modelos_por_cluster

#------------------------------------------------------------------------------
# MODELOS SUPERVISIONADOS POR CLUSTER SEM PCA USANDO TODAS AS VARIÁVEIS EXPLICATIVAS
#------------------------------------------------------------------------------

# Modelos supervisionados por cluster - Renda
metricas_clusters_renda_sem_pca, modelos_clusters_renda_sem_pca = treinar_modelos_por_cluster(
    X_renda,
    Y_renda_log,
    df_cluster_renda_sem_pca,
    "Renda - clusters sem PCA"
)

# Modelos supervisionados por cluster - Rendimento
metricas_clusters_rendim_sem_pca, modelos_clusters_rendim_sem_pca = treinar_modelos_por_cluster(
    X_rendim,
    Y_rendim_log,
    df_cluster_rendim_sem_pca,
    "Rendimento - clusters sem PCA"
)

print("\nResultados por cluster sem PCA - Renda")
print(metricas_clusters_renda_sem_pca.to_string(index=False))

print("\nResultados por cluster sem PCA - Rendimento")
print(metricas_clusters_rendim_sem_pca.to_string(index=False))

#------------------------------------------------------------------------------
# MODELOS SUPERVISIONADOS POR CLUSTER COM PCA USANDO COMPONENTES PRINCIPAIS
#------------------------------------------------------------------------------

# Selecionar colunas das componentes principais
pc_cols_renda = [col for col in df_cluster_renda.columns if col.startswith('PC')]
pc_cols_rendim = [col for col in df_cluster_rendim.columns if col.startswith('PC')]

# Criar matrizes X apenas com scores PCA
X_renda_pca = df_cluster_renda[pc_cols_renda].copy()
X_rendim_pca = df_cluster_rendim[pc_cols_rendim].copy()

# Modelos supervisionados por cluster - Renda com PCA
metricas_clusters_renda_pca, modelos_clusters_renda_pca = treinar_modelos_por_cluster(
    X_renda_pca,
    Y_renda_log,
    df_cluster_renda,
    "Renda com PCA"
)

# Modelos supervisionados por cluster - Rendimento com PCA
metricas_clusters_rendim_pca, modelos_clusters_rendim_pca = treinar_modelos_por_cluster(
    X_rendim_pca,
    Y_rendim_log,
    df_cluster_rendim,
    "Rendimento com PCA"
)

print("\nResultados por cluster - Renda com PCA")
print(metricas_clusters_renda_pca.to_string(index=False))

print("\nResultados por cluster - Rendimento com PCA")
print(metricas_clusters_rendim_pca.to_string(index=False))

#------------------------------------------------------------------------------
# MODELOS SUPERVISIONADOS POR CLUSTER COM PCA USANDO TODAS AS VARIÁVEIS EXPLICATIVAS
#------------------------------------------------------------------------------

# Modelos supervisionados por cluster - Renda
metricas_clusters_renda, modelos_clusters_renda = treinar_modelos_por_cluster(
    X_renda,
    Y_renda_log,
    df_cluster_renda,
    "Renda - clusters com PCA"
)

# Modelos supervisionados por cluster - Rendimento
metricas_clusters_rendim, modelos_clusters_rendim = treinar_modelos_por_cluster(
    X_rendim,
    Y_rendim_log,
    df_cluster_rendim,
    "Rendimento - clusters com PCA"
)

print("\nResultados por cluster com PCA - Renda")
print(metricas_clusters_renda.to_string(index=False))

print("\nResultados por cluster com PCA - Rendimento")
print(metricas_clusters_rendim.to_string(index=False))


#------------------------------------------------------------------------------
# EXTRAÇÃO DE PREVISÕES POR CLUSTER NA AMOSTRA DE TESTE
#------------------------------------------------------------------------------

def gerar_tabela_previsoes_teste_clusters(modelos_por_cluster, y_real, df_original, nome_alvo, usar_log=True):
    """
    Gera tabela de previsões apenas para as amostras de teste de cada cluster.
    """
    tabelas = []

    for cluster_id, resultado in modelos_por_cluster.items():
        X_test = resultado['X_test']
        modelo = resultado['best_model']

        previsoes = modelo.predict(X_test)

        if usar_log:
            previsoes = np.expm1(previsoes)

        idx_test = X_test.index

        df_res = pd.DataFrame({
            'Município': df_original.loc[idx_test, coluna_loc].values,
            'Cluster': cluster_id,
            'Modelo': resultado['best_model_name'],
            f'{nome_alvo}_Real': y_real.loc[idx_test].values,
            f'{nome_alvo}_Previsto': np.round(previsoes, 3)
        })

        df_res['Erro_Absoluto'] = np.abs(
            df_res[f'{nome_alvo}_Real'] - df_res[f'{nome_alvo}_Previsto']
        )
        
        df_res['Erro_Relativo_%'] = (
            df_res['Erro_Absoluto'] / df_res[f'{nome_alvo}_Real']
        ) * 100

        df_res['Erro_Relativo_%'] = df_res['Erro_Relativo_%'].round(2)

        tabelas.append(df_res)

    if len(tabelas) == 0:
        return pd.DataFrame()

    return pd.concat(tabelas).sort_values(by=['Cluster', 'Erro_Absoluto'])

#------------------------------------------------------------------------------
# EXTRAÇÃO DE PREVISÕES POR CLUSTER SEM PCA NA AMOSTRA DE TESTE COM TODAS AS VARIÁVEIS EXPLICATIVAS
#------------------------------------------------------------------------------

df_final_renda_teste_clusters_sem_pca = gerar_tabela_previsoes_teste_clusters(
    modelos_clusters_renda_sem_pca,
    Y_renda,
    df_municipios_com_renda,
    "Renda",
    usar_log=True
)

df_final_rendim_teste_clusters_sem_pca = gerar_tabela_previsoes_teste_clusters(
    modelos_clusters_rendim_sem_pca,
    Y_rendim,
    df_municipios,
    "Rendimento",
    usar_log=True
)

print("\n" + "="*80)
print("PREVISÕES NA AMOSTRA DE TESTE POR CLUSTER SEM PCA: VALOR DAS RENDAS (€/m²)")
print("="*80)
print(df_final_renda_teste_clusters_sem_pca.to_string(index=False))

print("\n" + "="*80)
print("PREVISÕES NA AMOSTRA DE TESTE POR CLUSTER SEM PCA: VALOR DOS RENDIMENTOS (milhares de €)")
print("="*80)
print(df_final_rendim_teste_clusters_sem_pca.to_string(index=False))

#------------------------------------------------------------------------------
# EXTRAÇÃO DE PREVISÕES POR CLUSTER COM PCA NA AMOSTRA DE TESTE COM PCA
#------------------------------------------------------------------------------

df_final_renda_teste_clusters_pca = gerar_tabela_previsoes_teste_clusters(
    modelos_clusters_renda_pca,
    Y_renda,
    df_municipios_com_renda,
    "Renda_PCA",
    usar_log=True
)

df_final_rendim_teste_clusters_pca = gerar_tabela_previsoes_teste_clusters(
    modelos_clusters_rendim_pca,
    Y_rendim,
    df_municipios,
    "Rendimento_PCA",
    usar_log=True
)

print("\n" + "="*80)
print("PREVISÕES NA AMOSTRA DE TESTE POR CLUSTER COM PCA: VALOR DAS RENDAS (€/m²)")
print("="*80)
print(df_final_renda_teste_clusters_pca.to_string(index=False))

print("\n" + "="*80)
print("PREVISÕES NA AMOSTRA DE TESTE POR CLUSTER COM PCA: VALOR DOS RENDIMENTOS (milhares de €)")
print("="*80)
print(df_final_rendim_teste_clusters_pca.to_string(index=False))

#------------------------------------------------------------------------------
# EXTRAÇÃO DE PREVISÕES POR CLUSTER COM PCA NA AMOSTRA DE TESTE COM TODAS AS VARIÁVEIS EXPLICATIVAS
#------------------------------------------------------------------------------

df_final_renda_teste_clusters = gerar_tabela_previsoes_teste_clusters(
    modelos_clusters_renda,
    Y_renda,
    df_municipios_com_renda,
    "Renda",
    usar_log=True
)

df_final_rendim_teste_clusters = gerar_tabela_previsoes_teste_clusters(
    modelos_clusters_rendim,
    Y_rendim,
    df_municipios,
    "Rendimento",
    usar_log=True
)

print("\n" + "="*80)
print("PREVISÕES NA AMOSTRA DE TESTE POR CLUSTER COM PCA E VAR. EXPLICATIVAS: VALOR DAS RENDAS (€/m²)")
print("="*80)
print(df_final_renda_teste_clusters.to_string(index=False))

print("\n" + "="*80)
print("PREVISÕES NA AMOSTRA DE TESTE POR CLUSTER COM PCA E VAR. EXPLICATIVAS: VALOR DOS RENDIMENTOS (milhares de €)")
print("="*80)
print(df_final_rendim_teste_clusters.to_string(index=False))
"""
# EXPORTAÇÃO
df_final_renda_teste_clusters_sem_pca.to_excel('Previsoes_Renda_teste_por_Cluster_sem_PCA.xlsx', index=False)
df_final_rendim_teste_clusters_sem_pca.to_excel('Previsoes_Rendimento_teste_por_Cluster_sem_PCA.xlsx', index=False)
df_final_renda_teste_clusters_pca.to_excel('Previsoes_Renda_teste_por_Cluster_PCA.xlsx', index=False)
df_final_rendim_teste_clusters_pca.to_excel('Previsoes_Rendimento_teste_por_Cluster_PCA.xlsx', index=False)
df_final_renda_teste_clusters.to_excel('Previsoes_Renda_teste_por_Cluster.xlsx', index=False)
df_final_rendim_teste_clusters.to_excel('Previsoes_Rendimento_teste_por_Cluster.xlsx', index=False)
"""

#------------------------------------------------------------------------------
# IMPORTÂNCIA DAS VARIÁVEIS NOS MODELOS POR CLUSTER
#------------------------------------------------------------------------------

def plot_importancia_previsao_clusters(modelos_por_cluster, nome_target):
    """
    Mostra as 5 variáveis mais importantes para a previsão
    em cada cluster, usando o melhor modelo desse cluster.

    Random Forest: usa feature_importances_
    OLS e Linear SVR: usa coef_
    """
    top_vars_por_cluster = {}

    for cluster_id, resultado in modelos_por_cluster.items():
        if resultado is None:
            continue

        importancias, tipo_importancia = obter_importancia_modelo(resultado)

        top5_vars = importancias.abs().nlargest(5).index
        top5 = importancias.loc[top5_vars].sort_values()

        top_vars_por_cluster[cluster_id] = top5.index.tolist()

        plt.figure(figsize=(10, 6))

        if resultado['best_model_name'] == 'R. Forest':
            top5.plot(kind='barh', color='teal')
        else:
            cores = ['firebrick' if v < 0 else 'teal' for v in top5.values]
            top5.plot(kind='barh', color=cores)
            plt.axvline(0, color='black', linewidth=0.8)

        plt.title(
            f'Top 5 variáveis mais importantes na previsão de {nome_target}\n'
            f'Cluster {cluster_id} - Modelo {resultado["best_model_name"]}'
        )
        plt.xlabel(tipo_importancia)
        plt.tight_layout()
        plt.show()

        print("\n" + "="*80)
        print(
            f"Importância preditiva - {nome_target} - "
            f"Cluster {cluster_id} - Modelo {resultado['best_model_name']}"
        )
        print("="*80)
        print(top5.sort_values(key=lambda x: x.abs(), ascending=False).to_string())

    return top_vars_por_cluster


"""
def plot_coeficientes_ols_variaveis_top_clusters(modelos_por_cluster, top_vars_por_cluster, nome_target):
    
    Mostra os coeficientes OLS das variáveis mais importantes
    para a previsão em cada cluster.
    
    tabelas_coeficientes = []

    for cluster_id, resultado in modelos_por_cluster.items():
        if resultado is None:
            continue

        variaveis_top = top_vars_por_cluster.get(cluster_id, [])

        if len(variaveis_top) == 0:
            continue

        coefs = pd.Series(
            resultado['modelo_ols'].coef_,
            index=resultado['X_f'].columns
        )

        coefs_top = coefs[variaveis_top].sort_values()

        df_coef = pd.DataFrame({
            'Cluster': cluster_id,
            'Variavel': coefs_top.index,
            'Coeficiente_OLS': coefs_top.values
        })

        tabelas_coeficientes.append(df_coef)

        plt.figure(figsize=(10, 6))
        coefs_top.plot(kind='barh', color='darkorange')
        plt.title(
            f'Coeficientes OLS das variáveis mais relevantes para {nome_target}\n'
            f'Cluster {cluster_id}'
        )
        plt.xlabel('Coeficiente OLS')
        plt.tight_layout()
        plt.show()

        print("\n" + "="*80)
        print(f"Coeficientes OLS - {nome_target} - Cluster {cluster_id}")
        print("="*80)
        print(coefs_top.to_string())

    if len(tabelas_coeficientes) == 0:
        return pd.DataFrame()

    return pd.concat(tabelas_coeficientes, ignore_index=True)
"""
#------------------------------------------------------------------------------
# IMPORTÂNCIA DAS VARIÁVEIS EXPLICATIVAS NOS MODELOS POR CLUSTER SEM PCA
#------------------------------------------------------------------------------

top_vars_clusters_renda_sem_pca = plot_importancia_previsao_clusters(
    modelos_clusters_renda_sem_pca,
    "Renda - clusters sem PCA"
)
"""
coef_ols_clusters_renda = plot_coeficientes_ols_variaveis_top_clusters(
    modelos_clusters_renda_sem_pca,
    top_vars_clusters_renda,
    "Renda"
)
"""
top_vars_clusters_rendim_sem_pca = plot_importancia_previsao_clusters(
    modelos_clusters_rendim_sem_pca,
    "Rendimento - clusters sem PCA"
)
"""
coef_ols_clusters_rendim = plot_coeficientes_ols_variaveis_top_clusters(
    modelos_clusters_rendim_sem_pca,
    top_vars_clusters_rendim,
    "Rendimento"
)
 """
#------------------------------------------------------------------------------
# IMPORTÂNCIA DAS COMPONENTES PRINCIPAIS NOS MODELOS POR CLUSTER COM PCA
#------------------------------------------------------------------------------

top_pcs_clusters_renda = plot_importancia_previsao_clusters(
    modelos_clusters_renda_pca,
    "Renda com PCA"
)
"""
coef_ols_pcs_clusters_renda = plot_coeficientes_ols_variaveis_top_clusters(
    modelos_clusters_renda_pca,
    top_pcs_clusters_renda,
    "Renda com PCA"
)
"""
top_pcs_clusters_rendim = plot_importancia_previsao_clusters(
    modelos_clusters_rendim_pca,
    "Rendimento com PCA"
)
"""
coef_ols_pcs_clusters_rendim = plot_coeficientes_ols_variaveis_top_clusters(
    modelos_clusters_rendim_pca,
    top_pcs_clusters_rendim,
    "Rendimento com PCA"
)
"""

# =============================================================================
# IMPORTÂNCIA DAS VARIÁVEIS EXPLICATIVAS NOS MODELOS POR CLUSTER COM PCA
# =============================================================================

top_vars_clusters_renda = plot_importancia_previsao_clusters(
    modelos_clusters_renda,
    "Renda - clusters com PCA"
)
"""
coef_ols_clusters_renda = plot_coeficientes_ols_variaveis_top_clusters(
    modelos_clusters_renda,
    top_vars_clusters_renda,
    "Renda"
)
"""
top_vars_clusters_rendim = plot_importancia_previsao_clusters(
    modelos_clusters_rendim,
    "Rendimento - clusters com PCA"
)
"""
coef_ols_clusters_rendim = plot_coeficientes_ols_variaveis_top_clusters(
    modelos_clusters_rendim,
    top_vars_clusters_rendim,
    "Rendimento"
)
 """


def mostrar_variaveis_mais_importantes_por_pc(pca, X_original, pc_cols, top_pcs_por_cluster, nome_analise):
    """
    Mostra quais variáveis originais mais contribuem para as PCs importantes.
    """
    X_f = X_original.drop(columns=[coluna_loc], errors='ignore').copy()

    loadings = pd.DataFrame(
        pca.components_.T,
        index=X_f.columns,
        columns=pc_cols
    )

    for cluster_id, pcs in top_pcs_por_cluster.items():
        print("\n" + "="*80)
        print(f"Interpretação das PCs mais importantes - {nome_analise} - Cluster {cluster_id}")
        print("="*80)

        for pc in pcs:
            if pc not in loadings.columns:
                continue

            top_variaveis = loadings[pc].abs().sort_values(ascending=False).head(10).index

            df_top = pd.DataFrame({
                'Variavel': top_variaveis,
                'Loading': loadings.loc[top_variaveis, pc],
                'Loading_abs': loadings.loc[top_variaveis, pc].abs()
            }).sort_values('Loading_abs', ascending=False)

            print(f"\n{pc} - variáveis que mais contribuem:")
            print(df_top.to_string(index=False))
            
pc_cols_renda = [col for col in df_cluster_renda.columns if col.startswith('PC')]
pc_cols_rendim = [col for col in df_cluster_rendim.columns if col.startswith('PC')]

mostrar_variaveis_mais_importantes_por_pc(
    pca_renda,
    X_renda,
    pc_cols_renda,
    top_pcs_clusters_renda,
    "Renda com PCA"
)

mostrar_variaveis_mais_importantes_por_pc(
    pca_rendim,
    X_rendim,
    pc_cols_rendim,
    top_pcs_clusters_rendim,
    "Rendimento com PCA"
)


# Parte Extra
"""
# =============================================================================
# PREVISÃO DA RENDA PARA MUNICÍPIOS SEM VALOR OBSERVADO
# =============================================================================

if len(df_municipios_sem_renda) > 0:

    X_sem_renda = df_municipios_sem_renda.drop(
        columns=[coluna_renda, coluna_rendim, educ_ref, setor_ref, 'log_renda', 'log_rendim'],
        errors='ignore'
    ).copy()

    # Garantir que tem exatamente as mesmas colunas usadas no treino
    X_sem_renda = X_sem_renda[resultado_renda['X_f'].columns]

    modelo_renda = resultado_renda['best_model']

    X_sem_renda_scaled = pd.DataFrame(
    resultado_renda['scaler'].transform(X_sem_renda),
    columns=X_sem_renda.columns,
    index=X_sem_renda.index
    )

    previsoes_log = modelo_renda.predict(X_sem_renda_scaled)

    previsoes_renda = np.expm1(previsoes_log)

    df_previsoes_sem_renda = pd.DataFrame({
        'Município': df_municipios_sem_renda[coluna_loc].values,
        'Renda_Prevista_€/m2': np.round(previsoes_renda, 3)
    })

    print("\n" + "="*80)
    print("PREVISÕES DA RENDA PARA MUNICÍPIOS SEM VALOR OBSERVADO")
    print("="*80)
    print(df_previsoes_sem_renda.to_string(index=False))
   
    df_previsoes_sem_renda.to_excel(
        'Previsoes_Renda_Municipios_sem_valor_observado.xlsx',
        index=False
    )
   
else:
    print("\nNão existem municípios sem valor observado de renda.")

# =============================================================================
# PREVISÃO DA RENDA PARA MUNICÍPIOS SEM VALOR OBSERVADO - COM PCA
# =============================================================================

if len(df_municipios_sem_renda) > 0:

    X_sem_renda = df_municipios_sem_renda.drop(
        columns=[coluna_renda, coluna_rendim, educ_ref, setor_ref, 'log_renda', 'log_rendim'],
        errors='ignore'
    ).copy()

    # Manter apenas as variáveis originais usadas no PCA da renda
    X_sem_renda_f = X_sem_renda.drop(columns=[coluna_loc], errors='ignore')
    X_treino_pca_base = X_renda.drop(columns=[coluna_loc], errors='ignore')

    X_sem_renda_f = X_sem_renda_f[X_treino_pca_base.columns]

    # Aplicar o mesmo scaler e o mesmo PCA usados na análise da renda
    X_sem_renda_scaled = scaler_renda.transform(X_sem_renda_f)
    X_sem_renda_pca_array = pca_renda.transform(X_sem_renda_scaled)

    X_sem_renda_pca = pd.DataFrame(
        X_sem_renda_pca_array,
        columns=pc_cols_renda,
        index=df_municipios_sem_renda.index
    )

    # Garantir que tem as mesmas colunas usadas no modelo PCA
    X_sem_renda_pca = X_sem_renda_pca[resultado_renda_pca['X_f'].columns]

    X_sem_renda_pca_scaled = pd.DataFrame(
        resultado_renda_pca['scaler'].transform(X_sem_renda_pca),
        columns=X_sem_renda_pca.columns,
        index=X_sem_renda_pca.index
        )

    previsoes_log_pca = resultado_renda_pca['best_model'].predict(X_sem_renda_pca_scaled)
    previsoes_renda_pca = np.expm1(previsoes_log_pca)

    df_previsoes_sem_renda_pca = pd.DataFrame({
        'Município': df_municipios_sem_renda[coluna_loc].values,
        'Renda_Prevista_PCA_€/m2': np.round(previsoes_renda_pca, 3)
    })

    print("\n" + "="*80)
    print("PREVISÕES DA RENDA PARA MUNICÍPIOS SEM VALOR OBSERVADO - MODELO COM PCA")
    print("="*80)
    print(df_previsoes_sem_renda_pca.to_string(index=False))
  
    df_previsoes_sem_renda_pca.to_excel(
        'Previsoes_Renda_Municipios_sem_valor_observado_PCA.xlsx',
        index=False
    )
    
else:
    print("\nNão existem municípios sem valor observado de renda.")
"""

# =============================================================================
# PREVISÃO DA RENDA PARA MUNICÍPIOS SEM VALOR OBSERVADO - ABORDAGEM HÍBRIDA
# Cluster 0: modelo por cluster com PCA
# Cluster 1: modelo global sem PCA
# =============================================================================

if len(df_municipios_sem_renda) > 0:

    X_sem_renda = df_municipios_sem_renda.drop(
        columns=[coluna_renda, coluna_rendim, educ_ref, setor_ref, 'log_renda', 'log_rendim'],
        errors='ignore'
    ).copy()

    # -------------------------------------------------------------------------
    # 1. Atribuir cluster aos municípios sem renda usando o clustering com PCA
    # -------------------------------------------------------------------------

    X_sem_renda_f = X_sem_renda.drop(columns=[coluna_loc], errors='ignore')
    X_treino_pca_base = X_renda.drop(columns=[coluna_loc], errors='ignore')

    X_sem_renda_f = X_sem_renda_f[X_treino_pca_base.columns]

    X_sem_renda_scaled_cluster = scaler_renda.transform(X_sem_renda_f)
    X_sem_renda_pca_array = pca_renda.transform(X_sem_renda_scaled_cluster)

    X_sem_renda_pca = pd.DataFrame(
        X_sem_renda_pca_array,
        columns=pc_cols_renda,
        index=df_municipios_sem_renda.index
    )

    clusters_previstos = modelo_cluster_renda.predict(X_sem_renda_pca_array)

    previsoes = []

    for idx, cluster_id in zip(df_municipios_sem_renda.index, clusters_previstos):

        # ---------------------------------------------------------------------
        # 2. Se for cluster 0, usar modelo supervisionado desse cluster com PCA
        # ---------------------------------------------------------------------
        if cluster_id == 0:

            resultado_cluster = modelos_clusters_renda_pca[cluster_id]
            modelo = resultado_cluster['best_model']
            scaler_modelo = resultado_cluster['scaler']

            X_novo = X_sem_renda_pca.loc[[idx], resultado_cluster['X_f'].columns]

            X_novo_scaled = pd.DataFrame(
                scaler_modelo.transform(X_novo),
                columns=X_novo.columns,
                index=X_novo.index
            )

            previsao_log = modelo.predict(X_novo_scaled)
            previsao_renda = np.expm1(previsao_log)[0]

            abordagem = 'Modelo por cluster com PCA'

        # ---------------------------------------------------------------------
        # 3. Se for outro cluster, usar modelo global sem PCA
        # ---------------------------------------------------------------------
        else:

            modelo = resultado_renda['best_model']
            scaler_modelo = resultado_renda['scaler']

            X_novo = X_sem_renda.loc[[idx], resultado_renda['X_f'].columns]

            X_novo_scaled = pd.DataFrame(
                scaler_modelo.transform(X_novo),
                columns=X_novo.columns,
                index=X_novo.index
            )

            previsao_log = modelo.predict(X_novo_scaled)
            previsao_renda = np.expm1(previsao_log)[0]

            abordagem = 'Modelo global'

        previsoes.append({
            'Município': df_municipios_sem_renda.loc[idx, coluna_loc],
            'Cluster_PCA': cluster_id,
            'Abordagem_usada': abordagem,
            'Modelo_usado': modelo.__class__.__name__,
            'Renda_Prevista_€/m2': round(previsao_renda, 3)
        })

    df_previsoes_sem_renda_hibrido = pd.DataFrame(previsoes)

    print("\n" + "="*80)
    print("PREVISÕES DA RENDA PARA MUNICÍPIOS SEM VALOR OBSERVADO - ABORDAGEM HÍBRIDA")
    print("="*80)
    print(df_previsoes_sem_renda_hibrido.to_string(index=False))
    """
    df_previsoes_sem_renda_hibrido.to_excel(
        'Previsoes_Renda_Municipios_sem_valor_observado_Hibrido.xlsx',
        index=False
    )
    """
    
# =============================================================================
# COMPARAÇÃO DAS RENDAS PREVISTAS COM A MÉDIA DA RESPETIVA NUTS III
# =============================================================================

nuts3 = [
    'Alto Minho', 'Cávado', 'Ave', 'Área Metropolitana do Porto',
    'Alto Tâmega e Barroso', 'Tâmega e Sousa', 'Douro',
    'Terras de Trás-os-Montes', 'Região de Aveiro', 'Região de Coimbra',
    'Região de Leiria', 'Viseu Dão Lafões', 'Beira Baixa',
    'Beiras e Serra da Estrela', 'Oeste', 'Médio Tejo',
    'Lezíria do Tejo', 'Grande Lisboa', 'Península de Setúbal',
    'Alentejo Litoral', 'Baixo Alentejo', 'Alto Alentejo',
    'Alentejo Central', 'Algarve',
    'Região Autónoma dos Açores', 'Região Autónoma da Madeira'
]

nuts_superiores = [
    'Portugal', 'Continente', 'Norte', 'Centro',
    'Oeste e Vale do Tejo', 'Alentejo'
]

# 1. Criar mapa Município -> NUTS III usando a ordem do ficheiro original
mapa_municipio_nuts3 = {}
nuts3_atual = None

for _, row in df.iterrows():
    loc = row[coluna_loc]

    if loc in nuts3:
        nuts3_atual = loc

    elif loc not in nuts_superiores and loc not in nuts3:
        mapa_municipio_nuts3[loc] = nuts3_atual

# 2. Tabela com valor médio da renda por NUTS III
df_renda_nuts3 = df[df[coluna_loc].isin(nuts3)][
    [coluna_loc, coluna_renda]
].copy()

df_renda_nuts3 = df_renda_nuts3.rename(columns={
    coluna_loc: 'NUTS III',
    coluna_renda: 'Renda_Media_NUTSIII'
})

# Evita duplicações no merge caso alguma NUTS III apareça repetida no ficheiro
df_renda_nuts3 = df_renda_nuts3.drop_duplicates(subset=['NUTS III'])


# 3. Escolher a tabela de previsões que queres comparar
# Troca esta linha conforme a previsão que queres analisar.
#df_comparacao_regional = df_previsoes_sem_renda.copy()

# Se estiveres a usar a previsão por cluster, usa por exemplo:
# df_comparacao_regional = df_previsoes_sem_renda_cluster_pca.copy()
# ou:
df_comparacao_regional = df_previsoes_sem_renda_hibrido.copy()

# 4. Identificar automaticamente a coluna da renda prevista
col_prevista = [
    col for col in df_comparacao_regional.columns
    if 'Renda_Prevista' in col
][0]

# 5. Adicionar NUTS III a cada município
df_comparacao_regional['NUTS III'] = df_comparacao_regional['Município'].map(
    mapa_municipio_nuts3
)

# 6. Juntar com a média regional
df_comparacao_regional = df_comparacao_regional.merge(
    df_renda_nuts3,
    on='NUTS III',
    how='left'
)

# 7. Calcular diferença face à média da região
df_comparacao_regional['Diferença_face_NUTSIII'] = (
    df_comparacao_regional[col_prevista]
    - df_comparacao_regional['Renda_Media_NUTSIII']
)

df_comparacao_regional['Diferença_%_face_NUTSIII'] = (
    df_comparacao_regional['Diferença_face_NUTSIII']
    / df_comparacao_regional['Renda_Media_NUTSIII']
) * 100

df_comparacao_regional['Diferença_face_NUTSIII'] = (
    df_comparacao_regional['Diferença_face_NUTSIII'].round(3)
)

df_comparacao_regional['Diferença_%_face_NUTSIII'] = (
    df_comparacao_regional['Diferença_%_face_NUTSIII'].round(2)
)

# 8. Resultado final
print("\n" + "="*80)
print("COMPARAÇÃO DAS RENDAS PREVISTAS COM A MÉDIA DA RESPETIVA NUTS III")
print("="*80)
print(df_comparacao_regional.to_string(index=False))
"""
df_comparacao_regional.to_excel(
    'Comparacao_Rendas_Previstas_com_Media_NUTSIII.xlsx',
    index=False
)

else:
    print("\nNão existem municípios sem valor observado de renda.")
"""
# =============================================================================
# EXPORTAÇÃO DOS MODELOS PARA A APP STREAMLIT
# =============================================================================
import joblib

print("\nA exportar ficheiros para a App Streamlit...")

# 1. Guardar os melhores modelos preditivos
joblib.dump(resultado_renda['best_model'], 'modelo_renda_vencedor.pkl')
joblib.dump(resultado_rendim['best_model'], 'modelo_rendim_vencedor.pkl')

# 2. Guardar os Scalers 
joblib.dump(resultado_renda['scaler'], 'scaler_renda.pkl')
joblib.dump(resultado_rendim['scaler'], 'scaler_rendim.pkl')

# 3. Guardar as features definindo o NOME DO MUNICÍPIO como Índice (Resolve os números na App!)
X_renda_app = X_renda.set_index(coluna_loc)
joblib.dump(X_renda_app, 'features_municipios.pkl')

# 4. Guardar os dados 100% originais para a App ler a população real (sem o Log)
df_originais_app = df_original.set_index(coluna_loc)
joblib.dump(df_originais_app, 'dados_originais.pkl')

print("Ficheiros .pkl gerados com sucesso e com os índices corrigidos!")