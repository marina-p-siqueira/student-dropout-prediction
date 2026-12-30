# -*- coding: utf-8 -*-
"""CESAE Digital | Etapa 3: primeira regressão logística.

Lê exclusivamente a base geral tratada, sem a modificar.
- Treino: ações iniciadas em 2020–2022 e terminadas antes de 01/01/2023.
- Teste reservado: ações iniciadas em 2023 (SEM avaliação nesta etapa).
- Preditores: seis segmentadores aprovados; tipo_accao NÃO é preditor.

Estrutura esperada:
    Projeto_BI_CEASE/
        02_ETL_Geral/base_geral_tratada.csv
        04_Modelacao/04_Modelacao_Regressao_Logistica.py

Execução a partir da pasta 04_Modelacao:
    python 04_Modelacao_Regressao_Logistica.py

Usa apenas instruções sequenciais e objetos de bibliotecas existentes;
não define classes próprias, não refaz o ETL e não utiliza o teste para
escolher ou ajustar o modelo.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder


# -----------------------------------------------------------------------------
# 1. CONFIGURAÇÃO
# -----------------------------------------------------------------------------
PASTA = Path(__file__).resolve().parent
ORIGEM = PASTA.parent / "02_ETL_Geral" / "base_geral_tratada.csv"
PASTA_RESULTADOS = PASTA / "resultados"
DATA_LIMITE_TREINO = pd.Timestamp("2023-01-01")

# ÚNICAS variáveis explicativas da primeira versão, acordadas com o cliente.
# "tipo_accao" permanece no CSV, mas é excluída devido à inconsistência
# reconhecida na classificação da modularidade. Os filtros do ETL não mudam.
SEGMENTADORES = [
    "polo",
    "area",
    "modalidade_agrupada",
    "horario",
    "escalao_duracao",
    "publico_alvo",
]
ALVO = "abandono"


# -----------------------------------------------------------------------------
# 2. LER E CONFERIR A BASE TRATADA (NÃO MODIFICAR A ORIGEM)
# -----------------------------------------------------------------------------
print("1/7 | Ler e conferir a base geral tratada")
if not ORIGEM.is_file():
    raise FileNotFoundError(f"CSV não encontrado: {ORIGEM}")

base = pd.read_csv(ORIGEM, encoding="utf-8-sig", low_memory=False)
necessarias = ["IDInscrito", "IDAccao", "AnoInicio", "DtFim", ALVO, *SEGMENTADORES]
em_falta = [coluna for coluna in necessarias if coluna not in base.columns]
if em_falta:
    raise ValueError(f"Faltam colunas no CSV: {em_falta}")
if base["IDInscrito"].isna().any() or base["IDInscrito"].duplicated().any():
    raise ValueError("IDInscrito deve ser único e não nulo.")
if base["IDAccao"].isna().any():
    raise ValueError("Existem inscrições sem IDAccao.")
if not base[ALVO].isin([0, 1]).all():
    raise ValueError("A variável-alvo deve conter apenas 0 e 1.")

ano_inicio = pd.to_numeric(base["AnoInicio"], errors="coerce")
data_fim = pd.to_datetime(base["DtFim"], format="%Y-%m-%d", errors="coerce")
if ano_inicio.isna().any() or data_fim.isna().any():
    raise ValueError("AnoInicio ou DtFim contém valores inválidos.")


# -----------------------------------------------------------------------------
# 3. DIVISÃO TEMPORAL APROVADA — UMA AÇÃO NUNCA FICA EM AMBOS OS GRUPOS
# -----------------------------------------------------------------------------
print("2/7 | Separar treino e teste temporalmente")
filtro_treino = ano_inicio.between(2020, 2022) & data_fim.lt(DATA_LIMITE_TREINO)
filtro_teste = ano_inicio.eq(2023)

treino = base.loc[filtro_treino].copy().reset_index(drop=True)
teste = base.loc[filtro_teste].copy().reset_index(drop=True)
if treino.empty or teste.empty:
    raise ValueError("O treino ou o teste está vazio.")
if set(treino["IDAccao"]) & set(teste["IDAccao"]):
    raise ValueError("Há ações presentes simultaneamente no treino e no teste.")

print(f"  Treino: {len(treino):,} inscrições; {treino['IDAccao'].nunique()} ações")
print(f"  Teste reservado: {len(teste):,} inscrições; {teste['IDAccao'].nunique()} ações")


# -----------------------------------------------------------------------------
# 4. DEFINIR X, y E GUARDAR IDENTIFICADORES FORA DOS PREDITORES
# -----------------------------------------------------------------------------
print("3/7 | Selecionar exclusivamente seis segmentadores")
X_treino = treino[SEGMENTADORES].copy()
X_teste = teste[SEGMENTADORES].copy()  # fica reservado para a Etapa 4

y_treino = treino[ALVO].astype(int).copy()
# Não consultar y_teste para avaliar ou alterar o modelo nesta etapa.

ids_treino = treino[["IDInscrito", "IDAccao"]].copy()
ids_teste = teste[["IDInscrito", "IDAccao"]].copy()

if X_treino.isna().any().any() or X_teste.isna().any().any():
    raise ValueError("Existem ausentes em segmentadores; requerem análise antes da modelação.")
if y_treino.nunique() != 2:
    raise ValueError("É necessário que o treino contenha abandonos e não abandonos.")


# -----------------------------------------------------------------------------
# 5. CODIFICAR CATEGORIAS APENAS COM O TREINO
# -----------------------------------------------------------------------------
print("4/7 | Fazer One-Hot Encoding sem fuga de informação")

# Mantemos a codificação já aprovada na Etapa 2 (sem retirar uma categoria).
# Categorias novas no teste não causam erro; simplesmente não possuem um
# coeficiente de polo aprendido. A previsão recorre aos restantes atributos.
codificador = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_treino_num = codificador.fit_transform(X_treino)
X_teste_num = codificador.transform(X_teste)  # NÃO ajustar no teste
colunas_codificadas = codificador.get_feature_names_out(SEGMENTADORES)

print(f"  Segmentadores originais: {len(SEGMENTADORES)}")
print(f"  Colunas numéricas depois da codificação: {len(colunas_codificadas)}")


# -----------------------------------------------------------------------------
# 6. TREINAR A REGRESSÃO LOGÍSTICA E PRODUZIR EXEMPLOS DO TREINO
# -----------------------------------------------------------------------------
print("5/7 | Treinar a primeira regressão logística")

# L2 (l1_ratio=0.0): penaliza coeficientes muito grandes.
# Esta sintaxe evita o aviso de descontinuação de "penalty" nas versões novas.
# C=1.0: intensidade padrão da regularização (menor C = maior penalização).
# max_iter=1000: margem suficiente para o algoritmo terminar a otimização.
# Mantemos estes valores fixos, sem procurar configurações no teste.
modelo = LogisticRegression(l1_ratio=0.0, C=1.0, solver="lbfgs", max_iter=1000)
modelo.fit(X_treino_num, y_treino)

# predict_proba devolve duas colunas: P(0) e P(1).
# [:, 1] seleciona P(abandono = 1).
probabilidades_treino = modelo.predict_proba(X_treino_num)[:, 1]

# Todas as inscrições da mesma ação têm os mesmos seis segmentadores e,
# portanto, recebem a mesma probabilidade estimada no modelo inicial.
exemplos = pd.DataFrame({
    "IDAccao": ids_treino["IDAccao"],
    "probabilidade_abandono": probabilidades_treino,
}).drop_duplicates("IDAccao").head(5)

print(f"  Modelo treinado com {len(X_treino_num):,} inscrições.")
print(f"  Interceção matemática do modelo: {modelo.intercept_[0]:.4f}")
print("  Exemplos de probabilidades no TREINO (não são avaliação independente):")
for _, linha in exemplos.iterrows():
    print(f"    Ação {linha['IDAccao']:g}: {linha['probabilidade_abandono']:.1%}")


# -----------------------------------------------------------------------------
# 7. INTERPRETAR COEFICIENTES E ODDS RATIOS ENTRE CATEGORIAS
# -----------------------------------------------------------------------------
print("6/7 | Organizar coeficientes e odds ratios por segmentador")

# IMPORTANTE: na codificação aprovada, TODAS as categorias estão presentes.
# Por isso, exp(coeficiente) isoladamente NÃO é uma comparação com uma categoria
# real de referência. Para comparar categoria A com B do MESMO segmentador:
#     odds ratio(A vs B) = exp(coef_A - coef_B)
# Um OR > 1 indica maiores ODDS de abandono, mantendo os outros segmentadores
# constantes; NÃO equivale a multiplicar diretamente a probabilidade.
# Isto é associação estimada, não prova de causalidade.

registos = []
posicao = 0
for indice, segmento in enumerate(SEGMENTADORES):
    categorias = list(codificador.categories_[indice])
    # Referência explícita: primeira categoria por ordem do codificador.
    referencia = categorias[0]
    coef_referencia = float(modelo.coef_[0, posicao])

    for categoria in categorias:
        coef = float(modelo.coef_[0, posicao])
        comparacao = np.exp(coef - coef_referencia)
        filtro_categoria = X_treino[segmento].eq(categoria)
        n_inscricoes = int(filtro_categoria.sum())
        n_acoes = int(ids_treino.loc[filtro_categoria, "IDAccao"].nunique())

        registos.append({
            "segmentador": segmento,
            "categoria": str(categoria),
            "referencia": str(referencia),
            "coeficiente": round(coef, 6),
            "odds_ratio_vs_referencia": round(float(comparacao), 6),
            "inscricoes_treino": n_inscricoes,
            "acoes_treino": n_acoes,
        })
        posicao += 1

coeficientes = pd.DataFrame(registos)
assert posicao == len(colunas_codificadas) == X_treino_num.shape[1]

# Uma comparação especialmente fácil de explicar ao CESAE.
comparacao_modalidade = coeficientes.loc[
    coeficientes["segmentador"].eq("modalidade_agrupada"),
    ["categoria", "referencia", "odds_ratio_vs_referencia", "acoes_treino"],
]
print("  Comparação da modalidade (odds, não probabilidade):")
print(comparacao_modalidade.to_string(index=False))

# Guardar apenas os artefactos desta etapa numa pasta própria.
# Nunca modificar a base geral tratada.
PASTA_RESULTADOS.mkdir(exist_ok=True)
ficheiro_coeficientes = PASTA_RESULTADOS / "03_coeficientes_regressao_logistica.csv"
coeficientes.to_csv(ficheiro_coeficientes, index=False, encoding="utf-8-sig")

# Guardar modelo e codificador juntos para futura aplicação à Etapa 4/5.
# Por segurança, abrir ficheiros .joblib apenas se forem de origem confiável.
ficheiro_modelo = PASTA_RESULTADOS / "03_modelo_regressao_logistica.joblib"
joblib.dump({
    "modelo": modelo,
    "codificador": codificador,
    "segmentadores": SEGMENTADORES,
    "alvo": ALVO,
    "data_limite_treino": str(DATA_LIMITE_TREINO.date()),
}, ficheiro_modelo)

print("7/7 | Conclusão da Etapa 3")
print(f"  Coeficientes guardados: {ficheiro_coeficientes}")
print(f"  Modelo e codificador guardados: {ficheiro_modelo}")
print("  Teste de 2023 NÃO foi avaliado; isso pertence à Etapa 4.")
print("  CSV geral tratado preservado. Etapa 3 concluída.")
