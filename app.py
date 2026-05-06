import streamlit as st
import pandas as pd
import numpy as np
import joblib
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
import time

# =============================================================================
# FUNÇÕES GEOGRÁFICAS E DE VALIDAÇÃO
# =============================================================================

@st.cache_data
def obter_coordenadas_sede(municipio):
    geolocator = Nominatim(user_agent="simulador_rendas_sedes_v4")
    try:
        time.sleep(0.5) 
        query = f"Câmara Municipal de {municipio}, Portugal"
        loc = geolocator.geocode(query)
        if not loc:
            loc = geolocator.geocode(f"{municipio}, Portugal")
        if loc:
            return (loc.latitude, loc.longitude)
    except:
        return None
    return None

def estimar_distancia_estrada(coord_origem, coord_dest):
    lat1, lon1 = coord_origem
    lat2, lon2 = coord_dest
    
    dist_reta = geodesic(coord_origem, coord_dest).km
    dist_norte_sul = geodesic((lat1, lon1), (lat2, lon1)).km
    dist_este_oeste = geodesic((lat2, lon1), (lat2, lon2)).km
    dist_manhattan = dist_norte_sul + dist_este_oeste
    
    dist_base = max(dist_reta * 1.20, dist_manhattan * 1.05)
    fator_progressivo = 1.0 + (dist_reta * 0.0025)
    
    return dist_base * fator_progressivo

def validar_deslocacao_ilhas(origem, destino):
    ilhas = {
        'Santa Maria': ['Vila do Porto'],
        'São Miguel': ['Ponta Delgada', 'Ribeira Grande', 'Lagoa', 'Vila Franca do Campo', 'Povoação', 'Nordeste'],
        'Terceira': ['Angra do Heroísmo', 'Praia da Vitória'],
        'Graciosa': ['Santa Cruz da Graciosa'],
        'São Jorge': ['Velas', 'Calheta'],
        'Pico': ['Madalena', 'São Roque do Pico', 'Lajes do Pico'],
        'Faial': ['Horta'],
        'Flores': ['Santa Cruz das Flores', 'Lajes das Flores'],
        'Corvo': ['Corvo'],
        'Madeira': ['Funchal', 'Câmara de Lobos', 'São Vicente', 'Santana', 'Machico', 'Santa Cruz', 'Ribeira Brava', 'Ponta do Sol', 'Porto Moniz', 'Calheta'],
        'Porto Santo': ['Porto Santo']
    }
    
    if (origem == 'Horta' and destino == 'Madalena') or (origem == 'Madalena' and destino == 'Horta'):
        return True
        
    ilha_origem = [ilha for ilha, concelhos in ilhas.items() if origem in concelhos]
    ilha_destino = [ilha for ilha, concelhos in ilhas.items() if destino in concelhos]
    
    if not ilha_origem and not ilha_destino:
        return True
        
    if ilha_origem and ilha_destino:
        if set(ilha_origem).intersection(set(ilha_destino)):
            return True
        else:
            return False
            
    return True

# =============================================================================
# INICIALIZAÇÃO DE DADOS E MODELOS
# =============================================================================

@st.cache_resource
def load_data():
    modelo_renda = joblib.load('modelo_renda_vencedor.pkl')
    modelo_rendim = joblib.load('modelo_rendim_vencedor.pkl')
    scaler_renda = joblib.load('scaler_renda.pkl')
    scaler_rendim = joblib.load('scaler_rendim.pkl')
    df_features = joblib.load('features_municipios.pkl')
    df_originais = joblib.load('dados_originais.pkl')
    return modelo_renda, modelo_rendim, scaler_renda, scaler_rendim, df_features, df_originais

modelo_renda, modelo_rendim, scaler_renda, scaler_rendim, df_features, df_originais = load_data()

coluna_sup = 'Superfície média útil (m²) dos alojamentos familiares clássicos de residência habitual por Localização geográfica'

mapa_tipologias = {
    'T0 (Estúdio - aprox. 35 m²)': 35,
    'T1 (1 Quarto - aprox. 55 m²)': 55,
    'T2 (2 Quartos - aprox. 80 m²)': 80,
    'T3 (3 Quartos - aprox. 110 m²)': 110,
    'T4 (4 Quartos - aprox. 140 m²)': 140
}

# =============================================================================
# INTERFACE PRINCIPAL
# =============================================================================

st.set_page_config(page_title="Simulador de Rendas", page_icon="🏠", layout="wide")
st.title('🏠 Simulador de Arrendamento')
st.write("Verifica a viabilidade financeira e explora alternativas com base na localização das sedes de concelho.")
st.markdown("---")

tab1, tab2 = st.tabs(["💼 Já sei o meu salário", "🌍 Quero mudar de concelho"])

# -----------------------------------------------------------------------------
# SEPARADOR 1: O UTILIZADOR SABE O SALÁRIO
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("Avaliação de Viabilidade Financeira Atual")
    
    col1_t1, col2_t1, col3_t1 = st.columns(3)
    with col1_t1:
        municipios_disponiveis = df_features.index.tolist()
        municipio_t1 = st.selectbox('📍 Escolha o Município:', sorted(municipios_disponiveis), key='mun_t1')
    with col2_t1:
        tipologia_t1 = st.selectbox('🏠 Tipo de Apartamento:', list(mapa_tipologias.keys()), index=2, key='tip_t1')
    with col3_t1:
        rendimento_t1 = st.number_input('💰 Rendimento Mensal (€):', min_value=500.0, value=2000.0, step=100.0, key='rend_t1')

    distancia_limite_t1 = st.slider('🛣️ Distância máxima estimada de carro (km):', 
                                 min_value=10, max_value=50, value=30, step=1, key='dist_t1',
                                 help="Estimativa baseada na geometria das coordenadas.")

    if st.button('Simular Viabilidade', key='btn_t1'):
        area_t1 = mapa_tipologias[tipologia_t1]
        features_input_t1 = df_features.loc[[municipio_t1]].copy()
        features_input_t1[coluna_sup] = area_t1 # Injetar a área selecionada
        
        # Scaling e Previsão Log -> Real
        features_scaled_t1 = pd.DataFrame(scaler_renda.transform(features_input_t1), columns=features_input_t1.columns)
        renda_log_t1 = modelo_renda.predict(features_scaled_t1)[0]
        renda_m2_prevista_t1 = np.expm1(renda_log_t1)
        
        renda_total_t1 = renda_m2_prevista_t1 * area_t1
        taxa_esforco_t1 = (renda_total_t1 / rendimento_t1) * 100
        
        st.markdown("### 📊 Resultados da Simulação")
        m1, m2, m3 = st.columns(3)
        m1.metric("Valor Estimado na Zona", f"{renda_m2_prevista_t1:.2f} €/m²")
        m2.metric(f"Renda Estimada ({tipologia_t1[:2]})", f"{renda_total_t1:.2f} €")
        m3.metric("A Tua Taxa de Esforço", f"{taxa_esforco_t1:.1f} %")
        
        if taxa_esforco_t1 <= 30:
            st.success('🟢 **Viável!** Taxa de esforço saudável (Abaixo de 30%).')
        elif taxa_esforco_t1 <= 40:
            st.warning('🟡 **Atenção!** Orçamento apertado (Entre 30% e 40%).')
        else:
            st.error('🔴 **Inviável!** Risco elevado de incumprimento (Acima de 40%).')

        if taxa_esforco_t1 > 30:
            st.markdown("---")
            st.subheader(f"💡 O Plano B: Alternativas a menos de {distancia_limite_t1} km")
            
            # Prever renda para todo o país simulando a área selecionada
            df_simulacao_features = df_features.copy()
            df_simulacao_features[coluna_sup] = area_t1
            todas_features_scaled = pd.DataFrame(scaler_renda.transform(df_simulacao_features), columns=df_simulacao_features.columns)
            
            todas_previsoes_log = modelo_renda.predict(todas_features_scaled)
            todas_previsoes_m2 = np.expm1(todas_previsoes_log)
            
            df_simulacao = pd.DataFrame({'Município': df_features.index, 'Preco_m2_Prev': todas_previsoes_m2})
            df_simulacao['Renda_Estimada'] = df_simulacao['Preco_m2_Prev'] * area_t1
            df_simulacao['Taxa_Esforco_Estimada'] = (df_simulacao['Renda_Estimada'] / rendimento_t1) * 100
            
            viaveis = df_simulacao[(df_simulacao['Taxa_Esforco_Estimada'] <= 30) & (df_simulacao['Município'] != municipio_t1)].copy()
            viaveis = viaveis[viaveis['Município'].apply(lambda dest: validar_deslocacao_ilhas(municipio_t1, dest))]
            
            if not viaveis.empty:
                viaveis = viaveis.sort_values(by='Taxa_Esforco_Estimada', ascending=True)
                coords_origem = obter_coordenadas_sede(municipio_t1)
                viaveis_proximos = []
                
                if coords_origem:
                    with st.spinner(f'A calcular o algoritmo de distância progressiva...'):
                        limite_pesquisas = 60 
                        tentativas = 0
                        
                        for idx, row in viaveis.iterrows():
                            if tentativas >= limite_pesquisas: break
                            coords_dest = obter_coordenadas_sede(row['Município'])
                            tentativas += 1
                            if coords_dest:
                                distancia_estimada_carro = estimar_distancia_estrada(coords_origem, coords_dest)
                                if distancia_estimada_carro <= distancia_limite_t1:
                                    row_dict = row.to_dict()
                                    row_dict['Distancia'] = distancia_estimada_carro
                                    peso_deslocacao = distancia_estimada_carro * 0.5
                                    row_dict['Score_Final'] = row['Taxa_Esforco_Estimada'] + peso_deslocacao
                                    viaveis_proximos.append(row_dict)
                            if len(viaveis_proximos) >= 8: break
                
                if len(viaveis_proximos) > 0:
                    viaveis_proximos = sorted(viaveis_proximos, key=lambda x: x['Score_Final'])
                    top3_sugestoes = viaveis_proximos[:3]
                    
                    st.write(f"Considerando a poupança na renda vs. despesas de deslocação, sugerimos estas opções:")
                    cols_sug = st.columns(len(top3_sugestoes))
                    for i, row in enumerate(top3_sugestoes):
                        with cols_sug[i]:
                            st.success(f"📍 **{row['Município']}**\n\n🚗 Condução Estimada: **~{row['Distancia']:.0f} km**\n\n💸 Renda Estimada: **{row['Renda_Estimada']:.2f} €**\n\n📊 Taxa de Esforço: **{row['Taxa_Esforco_Estimada']:.1f} %**")
                else:
                    st.warning(f"Não encontrámos municípios viáveis num raio de {distancia_limite_t1} km. Tenta aumentar a distância ou reduzir a tipologia.")
            else:
                st.warning("Não encontrámos municípios viáveis com este orçamento acessíveis a partir da tua zona.")

# -----------------------------------------------------------------------------
# SEPARADOR 2: MUDANÇA DE CONCELHO (CENÁRIO TEÓRICO)
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("Estudo de Mercado Sócio-Económico")
    st.write("Analisa se o salário médio de um concelho é suficiente para a habitação local e descobre concelhos vizinhos mais equilibrados.")
    
    col1_t2, col2_t2 = st.columns(2)
    with col1_t2:
        municipio_t2 = st.selectbox('📍 Município de Destino:', sorted(municipios_disponiveis), key='mun_t2')
    with col2_t2:
        tipologia_t2 = st.selectbox('🏠 Tipo de Apartamento Desejado:', list(mapa_tipologias.keys()), index=2, key='tip_t2')

    aplicar_limite_t2 = st.checkbox("🌍 Limitar distância geográfica nas sugestões vizinhas", value=True)
    if aplicar_limite_t2:
        distancia_limite_t2 = st.slider('🛣️ Distância máxima para procurar mercados vizinhos (km):', 
                                     min_value=10, max_value=50, value=30, step=1, key='dist_t2')
    else:
        distancia_limite_t2 = float('inf')

    if st.button('Analisar Mercado Local', key='btn_t2'):
        area_t2 = mapa_tipologias[tipologia_t2]
        
        # Previsão da Renda (com scaling e exp)
        features_input_t2 = df_features.loc[[municipio_t2]].copy()
        features_input_t2[coluna_sup] = area_t2
        
        features_scaled_t2 = pd.DataFrame(scaler_renda.transform(features_input_t2), columns=features_input_t2.columns)
        renda_log_t2 = modelo_renda.predict(features_scaled_t2)[0]
        renda_m2_prevista_t2 = np.expm1(renda_log_t2)
        renda_total_t2 = renda_m2_prevista_t2 * area_t2
        
        # Previsão do Rendimento (com scaling e exp)
        features_rendim_t2 = features_input_t2.drop(columns=[coluna_sup], errors='ignore')
        features_rendim_scaled_t2 = pd.DataFrame(scaler_rendim.transform(features_rendim_t2), columns=features_rendim_t2.columns)
        
        rendim_log_t2 = modelo_rendim.predict(features_rendim_scaled_t2)[0]
        rendimento_anual_previsto_t2 = np.expm1(rendim_log_t2) * 1000 
        rendimento_mensal_previsto_t2 = rendimento_anual_previsto_t2 / 14 
        
        taxa_esforco_t2 = (renda_total_t2 / rendimento_mensal_previsto_t2) * 100
        
        st.markdown("### 📊 Estatísticas do Mercado Local")
        m1_t2, m2_t2, m3_t2 = st.columns(3)
        m1_t2.metric("Salário Bruto Médio Local", f"{rendimento_mensal_previsto_t2:.2f} €/mês")
        m2_t2.metric(f"Renda Média ({tipologia_t2[:2]})", f"{renda_total_t2:.2f} €")
        m3_t2.metric("Taxa de Esforço Média", f"{taxa_esforco_t2:.1f} %")
        
        if taxa_esforco_t2 <= 30:
            st.success(f'🟢 **Mercado Equilibrado!** O salário médio neste concelho cobre confortavelmente uma habitação deste tipo.')
        elif taxa_esforco_t2 <= 40:
            st.warning(f'🟡 **Mercado Desafiante.** Há uma sobrecarga financeira leve para o cidadão médio que procure este tipo de casa aqui.')
        else:
            st.error(f'🔴 **Crise Habitacional.** O salário médio local não é suficiente para suportar esta tipologia de forma saudável.')
            
        pop_real_t2 = df_originais.loc[municipio_t2, 'População residente (Nº)']
        empresas_real_t2 = df_originais.loc[municipio_t2, 'Total de empresas (Nº)']
        st.info(f"💡 **Contexto:** {municipio_t2} tem **{int(pop_real_t2):,} habitantes** e **{int(empresas_real_t2):,} empresas**.")

        if taxa_esforco_t2 > 30:
            st.markdown("---")
            if aplicar_limite_t2:
                st.subheader(f"💡 Alternativas na Região: Mercados a menos de {distancia_limite_t2} km")
            else:
                st.subheader("💡 Alternativas Viáveis em todo o País/Ilha")
                
            st.write("Verificámos as zonas onde o **Salário Médio Local** é suficiente para pagar a habitação sem exceder a taxa de 30%:")
            
            # Recalcular rendas para todos
            df_simulacao_t2_features = df_features.copy()
            df_simulacao_t2_features[coluna_sup] = area_t2
            todas_features_scaled_t2 = pd.DataFrame(scaler_renda.transform(df_simulacao_t2_features), columns=df_simulacao_t2_features.columns)
            todas_previsoes_log_t2 = modelo_renda.predict(todas_features_scaled_t2)
            todas_previsoes_m2_t2 = np.expm1(todas_previsoes_log_t2)
            
            # Recalcular rendimentos para todos
            features_rendim_todas = df_features.drop(columns=[coluna_sup], errors='ignore')
            features_rendim_todas_scaled = pd.DataFrame(scaler_rendim.transform(features_rendim_todas), columns=features_rendim_todas.columns)
            todas_previsoes_rendim_log = modelo_rendim.predict(features_rendim_todas_scaled)
            todas_previsoes_rendim = (np.expm1(todas_previsoes_rendim_log) * 1000) / 14
            
            df_sim_t2 = pd.DataFrame({
                'Município': df_features.index,
                'Preco_m2_Prev': todas_previsoes_m2_t2,
                'Rend_Mensal_Prev': todas_previsoes_rendim
            })
            
            df_sim_t2['Renda_Estimada'] = df_sim_t2['Preco_m2_Prev'] * area_t2
            df_sim_t2['Taxa_Esforco_Estimada'] = (df_sim_t2['Renda_Estimada'] / df_sim_t2['Rend_Mensal_Prev']) * 100
            
            viaveis_t2 = df_sim_t2[(df_sim_t2['Taxa_Esforco_Estimada'] <= 30) & (df_sim_t2['Município'] != municipio_t2)].copy()
            viaveis_t2 = viaveis_t2[viaveis_t2['Município'].apply(lambda dest: validar_deslocacao_ilhas(municipio_t2, dest))]
            
            if not viaveis_t2.empty:
                viaveis_t2 = viaveis_t2.sort_values(by='Taxa_Esforco_Estimada', ascending=True)
                coords_origem_t2 = obter_coordenadas_sede(municipio_t2)
                viaveis_proximos_t2 = []
                
                if coords_origem_t2:
                    with st.spinner(f'A mapear mercados saudáveis na vizinhança...'):
                        limite_pesquisas = 60 if aplicar_limite_t2 else 150
                        tentativas = 0
                        
                        for idx, row in viaveis_t2.iterrows():
                            if tentativas >= limite_pesquisas: break
                            coords_dest = obter_coordenadas_sede(row['Município'])
                            tentativas += 1
                            if coords_dest:
                                dist_estimada = estimar_distancia_estrada(coords_origem_t2, coords_dest)
                                if dist_estimada <= distancia_limite_t2:
                                    row_dict = row.to_dict()
                                    row_dict['Distancia'] = dist_estimada
                                    row_dict['Score_Final'] = row['Taxa_Esforco_Estimada'] + (dist_estimada * 0.5)
                                    viaveis_proximos_t2.append(row_dict)
                            if len(viaveis_proximos_t2) >= 8: break
                
                if len(viaveis_proximos_t2) > 0:
                    viaveis_proximos_t2 = sorted(viaveis_proximos_t2, key=lambda x: x['Score_Final'])
                    top3_sugestoes_t2 = viaveis_proximos_t2[:3]
                    
                    cols_sug_t2 = st.columns(len(top3_sugestoes_t2))
                    for i, row in enumerate(top3_sugestoes_t2):
                        with cols_sug_t2[i]:
                            st.success(f"📍 **{row['Município']}**\n\n🚗 Condução Estimada: **~{row['Distancia']:.0f} km**\n\n💰 Salário Local (Média): **{row['Rend_Mensal_Prev']:.0f} €**\n\n💸 Renda Estimada: **{row['Renda_Estimada']:.0f} €**\n\n📊 Taxa de Esforço da Região: **{row['Taxa_Esforco_Estimada']:.1f} %**")
                else:
                    st.warning(f"Não encontrámos municípios com o mercado em equilíbrio.")
            else:
                st.warning("Não há nenhum concelho na tua zona (nem na mesma ilha) onde o cidadão médio consiga suportar esta tipologia a 30% do seu salário.")