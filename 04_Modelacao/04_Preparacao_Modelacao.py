# -*- coding: utf-8 -*-
"""CESAE Digital | Etapa 2: preparação da modelação preditiva.

Objetivo: preparar treino (2020-2022) e teste (2023) para regressão logística.
Esta etapa NÃO treina modelos, NÃO faz previsões e NÃO modifica o CSV geral.

Estrutura esperada do projeto:
    projeto/
        02_ETL_Geral/base_geral_tratada.csv
        04_Modelacao/04_Preparacao_Modelacao.py

Executar no terminal: python 04_Preparacao_Modelacao.py
"""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import OneHotEncoder


# -----------------------------------------------------------------------------
# 1. CONFIGURAÇÕES
# -----------------------------------------------------------------------------
PASTA = Path(__file__).resolve().parent
ORIGEM = PASTA.parent / "02_ETL_Geral" / "base_geral_tratada.csv"
DATA_LIMITE_TREINO = pd.Timestamp("2023-01-01")  # limite exclusivo

# Seis segmentadores aprovados para a 1.ª versão do modelo.
# Decisão de negócio: "tipo_accao" permanece na base geral tratada, mas fica
# fora dos preditores porque o cliente identificou inconsistências na
# classificação da modularidade e autorizou a sua exclusão do modelo.
# Os onze filtros de elegibilidade do ETL mantêm-se inalterados.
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
# 2. CARREGAR A BASE GERAL TRATADA (SEM ALTERAR O FICHEIRO)
# -----------------------------------------------------------------------------
print("1/5 | Carregar e conferir a base tratada")
if not ORIGEM.is_file():
    raise FileNotFoundError(
        f"CSV não encontrado: {ORIGEM}\n"
        "Coloca este script em 04_Modelacao, ao lado da pasta 02_ETL_Geral."
    )

base = pd.read_csv(ORIGEM, encoding="utf-8-sig", low_memory=False)
colunas_necessarias = [
    "IDInscrito", "IDAccao", "AnoInicio", "DtFim", ALVO, *SEGMENTADORES
]
colunas_em_falta = [c for c in colunas_necessarias if c not in base.columns]
if colunas_em_falta:
    raise ValueError(f"Colunas em falta no CSV: {colunas_em_falta}")

# Conferências estruturais; as regras de limpeza do ETL NÃO são refeitas.
if base["IDInscrito"].isna().any() or base["IDInscrito"].duplicated().any():
    raise ValueError("IDInscrito deve identificar uma única linha e não ser nulo.")
if base["IDAccao"].isna().any():
    raise ValueError("Existem inscrições sem IDAccao.")
if not base[ALVO].isin([0, 1]).all():
    raise ValueError("A variável abandono deve conter apenas 0 ou 1.")

ano_inicio = pd.to_numeric(base["AnoInicio"], errors="coerce")
data_fim = pd.to_datetime(base["DtFim"], format="%Y-%m-%d", errors="coerce")
if ano_inicio.isna().any() or data_fim.isna().any():
    raise ValueError("Existem anos de início ou datas de fim inválidos.")


# -----------------------------------------------------------------------------
# 3. DIVISÃO TEMPORAL POR AÇÃO (METODOLOGIA APROVADA)
# -----------------------------------------------------------------------------
print("2/5 | Separar treino e teste temporalmente")

# Treino: ações iniciadas entre 2020 e 2022, MAS concluídas até 31/12/2022.
# Ações ainda em curso em 01/01/2023 não podem fornecer resultados ao treino.
filtro_treino = ano_inicio.between(2020, 2022) & data_fim.lt(DATA_LIMITE_TREINO)

# Teste final: todas as ações iniciadas em 2023 na base elegível.
# Mantemos o teste separado, sem o usar para aprender categorias.
filtro_teste = ano_inicio.eq(2023)

treino = base.loc[filtro_treino].copy().reset_index(drop=True)
teste = base.loc[filtro_teste].copy().reset_index(drop=True)

if treino.empty or teste.empty:
    raise ValueError("O treino ou o teste ficou vazio. Confirma os anos da base.")
if set(treino["IDAccao"]) & set(teste["IDAccao"]):
    raise ValueError("Existe a mesma ação nos dois conjuntos: divisão inválida.")

# Estes valores são apenas auditoria, não condições fixadas para filtrar dados.
excluidas_por_corte = (
    ano_inicio.between(2020, 2022) & data_fim.ge(DATA_LIMITE_TREINO)
).sum()
print(f"  Treino: {len(treino):,} inscrições | {treino['IDAccao'].nunique()} ações")
print(f"  Teste:  {len(teste):,} inscrições | {teste['IDAccao'].nunique()} ações")
print(f"  Fora do treino por ainda estarem em curso no corte: {excluidas_por_corte:,} inscrições")


# -----------------------------------------------------------------------------
# 4. DEFINIR X (PREDITORES), y (ALVO) E IDENTIFICADORES
# -----------------------------------------------------------------------------
print("3/5 | Selecionar seis segmentadores e o alvo")

X_treino = treino[SEGMENTADORES].copy()
X_teste = teste[SEGMENTADORES].copy()
y_treino = treino[ALVO].astype(int).copy()
y_teste = teste[ALVO].astype(int).copy()

# Preservar os identificadores para juntar probabilidades e agregar por ação
# nas etapas posteriores. Eles NÃO entram em X e NÃO são preditores.
ids_treino = treino[["IDInscrito", "IDAccao"]].copy()
ids_teste = teste[["IDInscrito", "IDAccao"]].copy()

# As seis colunas não têm ausentes no CSV final fornecido.
# Se uma versão futura tiver ausentes, parar para analisar em vez de imputar
# automaticamente e introduzir uma regra nova sem validação.
if X_treino.isna().any().any() or X_teste.isna().any().any():
    raise ValueError("Existem ausentes nos segmentadores. É necessário analisar antes de codificar.")


# -----------------------------------------------------------------------------
# 5. ONE-HOT ENCODING: AJUSTAR SÓ NO TREINO; APLICAR DEPOIS AO TESTE
# -----------------------------------------------------------------------------
print("4/5 | Codificar categorias sem fuga de informação")

# A regressão logística necessita de números, não de textos.
# Exemplo: modalidade_agrupada = 'Online' ou 'Presencial' passa a colunas 0/1.
# Não retiramos uma categoria por variável nesta etapa (drop=None).
# handle_unknown='ignore' permite categorias novas no teste: todas as colunas
# dessa variável ficam a zero, pois o treino não conhecia essa categoria.
# Isso NÃO significa que o modelo aprendeu o efeito específico da categoria nova.
codificador = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

# fit_transform: aprende categorias e transforma SOMENTE o treino.
matriz_treino = codificador.fit_transform(X_treino)

# transform: usa as mesmas categorias aprendidas para transformar o teste.
# Nunca fazer fit nem fit_transform no teste.
matriz_teste = codificador.transform(X_teste)

nomes_colunas = codificador.get_feature_names_out(SEGMENTADORES)
X_treino_codificado = pd.DataFrame(
    matriz_treino, columns=nomes_colunas, index=X_treino.index
)
X_teste_codificado = pd.DataFrame(
    matriz_teste, columns=nomes_colunas, index=X_teste.index
)

# Auditoria: indicar categorias do teste que não apareceram no treino.
# É apenas um relatório; NÃO usamos o teste para alterar o codificador.
for coluna in SEGMENTADORES:
    novas = sorted(set(X_teste[coluna].unique()) - set(X_treino[coluna].unique()))
    if novas:
        quantidade = X_teste[coluna].isin(novas).sum()
        print(f"  Categoria(s) não vista(s) em '{coluna}': {novas} ({quantidade} inscrições)")


# -----------------------------------------------------------------------------
# 6. RESUMO FINAL — ETAPA 2 CONCLUÍDA
# -----------------------------------------------------------------------------
print("5/5 | Conferir a preparação")
assert X_treino_codificado.columns.equals(X_teste_codificado.columns)
assert len(X_treino_codificado) == len(y_treino) == len(ids_treino)
assert len(X_teste_codificado) == len(y_teste) == len(ids_teste)

print(f"  Variáveis originais em X: {len(SEGMENTADORES)}")
print(f"  Colunas numéricas após codificação: {len(nomes_colunas)}")
print(f"  Abandonos no treino: {y_treino.sum()} ({y_treino.mean():.2%})")
print(f"  Abandonos no teste:  {y_teste.sum()} ({y_teste.mean():.2%})")
print("  IDInscrito e IDAccao preservados fora de X: OK")
print("  Etapa 2 concluída. Nenhum modelo foi treinado e nenhum CSV foi modificado.")

# Na Etapa 3, continuaremos a partir das variáveis em memória:
# X_treino_codificado, X_teste_codificado, y_treino, y_teste,
# ids_treino, ids_teste e codificador.
