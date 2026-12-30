# -*- coding: utf-8 -*-
"""CESAE Digital | Etapa 4: avaliar a regressão logística.

Usa o modelo guardado na Etapa 3. NÃO treina nem altera o modelo.
Compara o teste temporal de 2023 com duas referências históricas e avalia
os resultados por inscrição e, sobretudo, por ação formativa.

Estrutura esperada:
    Projeto_BI_CEASE/
        02_ETL_Geral/base_geral_tratada.csv
        04_Modelacao/
            04_Avaliacao_Regressao_Logistica.py
            resultados/03_modelo_regressao_logistica.joblib

Executar na pasta 04_Modelacao:
    python 04_Avaliacao_Regressao_Logistica.py

Não modifica a base tratada. Sem classes próprias e sem reajustar parâmetros
com base no conjunto de teste. Os ficheiros de saída vão para resultados/.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


# -----------------------------------------------------------------------------
# 1. CONFIGURAÇÃO: decisões metodológicas já aprovadas
# -----------------------------------------------------------------------------
PASTA = Path(__file__).resolve().parent
ORIGEM = PASTA.parent / "02_ETL_Geral" / "base_geral_tratada.csv"
RESULTADOS = PASTA / "resultados"
FICHEIRO_MODELO = RESULTADOS / "03_modelo_regressao_logistica.joblib"
LIMITE_TREINO = pd.Timestamp("2023-01-01")

SEGMENTADORES = [
    "polo", "area", "modalidade_agrupada", "horario",
    "escalao_duracao", "publico_alvo",
]
ALVO = "abandono"

# Benchmark simples definido ANTES da avaliação do teste.
# A referência segmentada usa apenas duas características já aprovadas.
CHAVES_HISTORICAS = ["modalidade_agrupada", "escalao_duracao"]


# -----------------------------------------------------------------------------
# 2. LER A BASE E RECUPERAR O MESMO CORTE TEMPORAL DA ETAPA 3
# -----------------------------------------------------------------------------
print("1/7 | Ler a base e confirmar o corte temporal")
if not ORIGEM.is_file():
    raise FileNotFoundError(f"Falta o CSV geral tratado: {ORIGEM}")
if not FICHEIRO_MODELO.is_file():
    raise FileNotFoundError(
        f"Falta o modelo da Etapa 3: {FICHEIRO_MODELO}\n"
        "Executa primeiro 04_Modelacao_Regressao_Logistica.py."
    )

base = pd.read_csv(ORIGEM, encoding="utf-8-sig", low_memory=False)
necessarias = [
    "IDInscrito", "IDAccao", "CodigoAccao", "AnoInicio", "DtFim",
    ALVO, *SEGMENTADORES,
]
if any(c not in base.columns for c in necessarias):
    raise ValueError("Faltam colunas da base necessárias para avaliar o modelo.")
if base["IDInscrito"].isna().any() or base["IDInscrito"].duplicated().any():
    raise ValueError("IDInscrito deve ser único e não nulo.")
if not base[ALVO].isin([0, 1]).all():
    raise ValueError("A variável-alvo contém valores diferentes de 0 ou 1.")

ano = pd.to_numeric(base["AnoInicio"], errors="coerce")
fim = pd.to_datetime(base["DtFim"], format="%Y-%m-%d", errors="coerce")
if ano.isna().any() or fim.isna().any():
    raise ValueError("AnoInicio/DtFim inválidos; interromper para verificação.")

# Apenas resultados disponíveis antes de 2023 entram na referência histórica.
treino = base.loc[ano.between(2020, 2022) & fim.lt(LIMITE_TREINO)].copy()
teste = base.loc[ano.eq(2023)].copy()
if treino.empty or teste.empty:
    raise ValueError("Conjunto de treino ou teste vazio.")
if set(treino["IDAccao"]) & set(teste["IDAccao"]):
    raise ValueError("Ações repetidas entre treino e teste.")
if teste[SEGMENTADORES].isna().any().any():
    raise ValueError("Existem valores ausentes nos segmentadores do teste.")
print(f"  Histórico: {len(treino):,} inscrições; {treino['IDAccao'].nunique()} ações")
print(f"  Teste 2023: {len(teste):,} inscrições; {teste['IDAccao'].nunique()} ações")


# -----------------------------------------------------------------------------
# 3. CARREGAR MODELO TREINADO; TRANSFORMAR E PREVER O TESTE
# -----------------------------------------------------------------------------
print("2/7 | Carregar o modelo fixo e prever o teste de 2023")
# Nota de segurança: carregar ficheiros joblib apenas de origem confiável.
artefacto = joblib.load(FICHEIRO_MODELO)
modelo = artefacto["modelo"]
codificador = artefacto["codificador"]
if artefacto["segmentadores"] != SEGMENTADORES:
    raise ValueError("Os segmentadores do modelo guardado não são os seis aprovados.")
if artefacto["alvo"] != ALVO or artefacto["data_limite_treino"] != "2023-01-01":
    raise ValueError("Metadados do modelo não correspondem à avaliação acordada.")

X_teste = teste[SEGMENTADORES].copy()
y_teste = teste[ALVO].astype(int)
X_teste_num = codificador.transform(X_teste)  # SEM fit ou fit_transform
if X_teste_num.shape[1] != modelo.n_features_in_:
    raise ValueError("Número de colunas codificadas incompatível com o modelo.")

# P(1): risco estimado de abandono para cada inscrição.
prob_modelo = modelo.predict_proba(X_teste_num)[:, 1]

# Polo sem categoria aprendida: haverá probabilidade, mas não efeito próprio do polo.
indice_polo = SEGMENTADORES.index("polo")
polos_treino = set(codificador.categories_[indice_polo])
polo_novo = ~teste["polo"].isin(polos_treino)


# -----------------------------------------------------------------------------
# 4. DEFINIR BENCHMARKS APENAS COM O HISTÓRICO (SEM OUTROS ALGORITMOS)
# -----------------------------------------------------------------------------
print("3/7 | Preparar duas referências históricas com dados do treino")
# 1) Referência global: mesma taxa histórica para todas as inscrições.
taxa_global = float(treino[ALVO].mean())
prob_global = np.full(len(teste), taxa_global)

# 2) Referência por modalidade x escalão. Se a combinação nunca apareceu no
# histórico, utiliza-se a taxa global, sem consultar os desfechos de 2023.
taxas_segmentadas = (
    treino.groupby(CHAVES_HISTORICAS, dropna=False)[ALVO]
    .mean()
    .rename("taxa_historica_segmentada")
    .reset_index()
)
teste_historico = teste[CHAVES_HISTORICAS].merge(
    taxas_segmentadas, on=CHAVES_HISTORICAS, how="left", sort=False
)
sem_historico = teste_historico["taxa_historica_segmentada"].isna()
prob_segmentada = (
    teste_historico["taxa_historica_segmentada"]
    .fillna(taxa_global)
    .to_numpy(dtype=float)
)
print(f"  Taxa histórica global: {taxa_global:.2%}")
print(f"  Inscrições com combinação sem histórico: {int(sem_historico.sum())}")


# -----------------------------------------------------------------------------
# 5. GERAR RESULTADOS POR INSCRIÇÃO E AGREGAR POR AÇÃO
# -----------------------------------------------------------------------------
print("4/7 | Comparar probabilidades e resultados reais por ação")
previsoes = teste[["IDInscrito", "IDAccao", "CodigoAccao", *SEGMENTADORES]].copy()
previsoes["abandono_real"] = y_teste.to_numpy()
previsoes["prob_modelo"] = prob_modelo
previsoes["prob_historica_global"] = prob_global
previsoes["prob_historica_segmentada"] = prob_segmentada
previsoes["polo_nao_visto_no_treino"] = polo_novo.to_numpy()

# O abandono esperado = soma das probabilidades das inscrições da ação.
# A taxa prevista = média das probabilidades das inscrições dessa ação.
por_acao = previsoes.groupby("IDAccao", as_index=False).agg(
    CodigoAccao=("CodigoAccao", "first"),
    polo=("polo", "first"),
    area=("area", "first"),
    modalidade_agrupada=("modalidade_agrupada", "first"),
    horario=("horario", "first"),
    escalao_duracao=("escalao_duracao", "first"),
    publico_alvo=("publico_alvo", "first"),
    inscricoes_observadas=("IDInscrito", "size"),
    abandonos_reais=("abandono_real", "sum"),
    abandonos_previstos_modelo=("prob_modelo", "sum"),
    taxa_prevista_modelo=("prob_modelo", "mean"),
    abandonos_previstos_historica_global=("prob_historica_global", "sum"),
    taxa_prevista_historica_global=("prob_historica_global", "mean"),
    abandonos_previstos_historica_segmentada=("prob_historica_segmentada", "sum"),
    taxa_prevista_historica_segmentada=("prob_historica_segmentada", "mean"),
    polo_nao_visto_no_treino=("polo_nao_visto_no_treino", "first"),
)
por_acao["taxa_real"] = por_acao["abandonos_reais"] / por_acao["inscricoes_observadas"]

# Verificar que, dentro de uma ação, os atributos de planeamento são iguais.
for coluna in SEGMENTADORES:
    if (teste.groupby("IDAccao")[coluna].nunique(dropna=False) > 1).any():
        raise ValueError(f"Há valores de {coluna} diferentes na mesma ação.")

for nome in ["modelo", "historica_global", "historica_segmentada"]:
    por_acao[f"erro_taxa_pp_{nome}"] = (
        por_acao[f"taxa_prevista_{nome}"] - por_acao["taxa_real"]
    ) * 100
    por_acao[f"erro_abs_taxa_pp_{nome}"] = por_acao[f"erro_taxa_pp_{nome}"].abs()
    por_acao[f"erro_abs_abandonos_{nome}"] = (
        por_acao[f"abandonos_previstos_{nome}"] - por_acao["abandonos_reais"]
    ).abs()


# -----------------------------------------------------------------------------
# 6. MÉTRICAS: INSCRIÇÕES, AÇÕES, CALIBRAÇÃO E POLOS NÃO VISTOS
# -----------------------------------------------------------------------------
print("5/7 | Calcular métricas por inscrição e por ação")
metricas = []
for nome, prob in [
    ("modelo", prob_modelo),
    ("historica_global", prob_global),
    ("historica_segmentada", prob_segmentada),
]:
    erro_pp = por_acao[f"erro_taxa_pp_{nome}"]
    metricas.append({
        "metodo": nome,
        "roc_auc_inscricao": roc_auc_score(y_teste, prob),
        "brier_inscricao": brier_score_loss(y_teste, prob),
        "mae_taxa_acao_pp": erro_pp.abs().mean(),
        "mae_taxa_acao_ponderado_pp": np.average(
            erro_pp.abs(), weights=por_acao["inscricoes_observadas"]
        ),
        "vies_taxa_acao_pp": erro_pp.mean(),
        "mae_abandonos_acao": por_acao[f"erro_abs_abandonos_{nome}"].mean(),
        "abandonos_totais_previstos": por_acao[f"abandonos_previstos_{nome}"].sum(),
        "abandonos_totais_reais": por_acao["abandonos_reais"].sum(),
    })
metricas = pd.DataFrame(metricas)

# Calibração das probabilidades individuais do modelo em intervalos de 10 p.p.
cal = pd.DataFrame({"prob": prob_modelo, "real": y_teste.to_numpy()})
cal["faixa"] = pd.cut(cal["prob"], bins=np.linspace(0, 1, 11), include_lowest=True)
calibracao = cal.groupby("faixa", observed=True).agg(
    inscricoes=("real", "size"),
    probabilidade_media=("prob", "mean"),
    taxa_real=("real", "mean"),
).reset_index()
calibracao["faixa"] = calibracao["faixa"].astype(str)

# Diagnóstico previsto na Etapa 1: o modelo é pior nos polos desconhecidos?
diagnostico_polos = por_acao.groupby("polo_nao_visto_no_treino").agg(
    acoes=("IDAccao", "size"),
    inscricoes=("inscricoes_observadas", "sum"),
    abandonos_reais=("abandonos_reais", "sum"),
    abandonos_previstos=("abandonos_previstos_modelo", "sum"),
    mae_taxa_acao_pp=("erro_abs_taxa_pp_modelo", "mean"),
    mae_abandonos_acao=("erro_abs_abandonos_modelo", "mean"),
).reset_index()
diagnostico_polos["taxa_real_ponderada"] = (
    diagnostico_polos["abandonos_reais"] / diagnostico_polos["inscricoes"]
)
diagnostico_polos["taxa_prevista_ponderada"] = (
    diagnostico_polos["abandonos_previstos"] / diagnostico_polos["inscricoes"]
)


# -----------------------------------------------------------------------------
# 7. EXPORTAR RESULTADOS, DOIS GRÁFICOS E RELATÓRIO AUTOMÁTICO
# -----------------------------------------------------------------------------
print("6/7 | Guardar tabelas e gráficos de avaliação")
RESULTADOS.mkdir(exist_ok=True)
previsoes.to_csv(RESULTADOS / "04_previsoes_inscricoes_teste_2023.csv", index=False, encoding="utf-8-sig")
por_acao.to_csv(RESULTADOS / "04_previsoes_acoes_teste_2023.csv", index=False, encoding="utf-8-sig")
metricas.round(6).to_csv(RESULTADOS / "04_metricas_modelo_e_referencias.csv", index=False, encoding="utf-8-sig")
calibracao.round(6).to_csv(RESULTADOS / "04_calibracao_modelo.csv", index=False, encoding="utf-8-sig")
diagnostico_polos.round(6).to_csv(RESULTADOS / "04_diagnostico_polos.csv", index=False, encoding="utf-8-sig")

plt.figure(figsize=(6, 5))
plt.plot([0, 1], [0, 1], linestyle="--", label="Calibração ideal")
plt.plot(calibracao["probabilidade_media"], calibracao["taxa_real"], marker="o", label="Modelo")
plt.xlabel("Probabilidade média prevista")
plt.ylabel("Frequência real de abandono")
plt.title("Calibração no teste de 2023")
plt.legend()
plt.tight_layout()
plt.savefig(RESULTADOS / "04_grafico_calibracao.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 5))
plt.scatter(por_acao["taxa_real"], por_acao["taxa_prevista_modelo"], alpha=0.6)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("Taxa real de abandono por ação")
plt.ylabel("Taxa prevista pelo modelo")
plt.title("Taxas previstas vs. reais — ações de 2023")
plt.tight_layout()
plt.savefig(RESULTADOS / "04_grafico_taxas_por_acao.png", dpi=150)
plt.close()

m = metricas.set_index("metodo")
principal = m.loc["modelo"]
global_ = m.loc["historica_global"]
segmentada = m.loc["historica_segmentada"]
linhas = [
    "# CESAE — Avaliação da regressão logística (Etapa 4)", "",
    "Avaliação histórica fora do treino: ações iniciadas em 2023.",
    "O modelo foi carregado do ficheiro joblib da Etapa 3, sem reajuste.", "",
    f"- Treino histórico (referências): {len(treino)} inscrições / {treino['IDAccao'].nunique()} ações.",
    f"- Teste: {len(teste)} inscrições / {len(por_acao)} ações.",
    f"- Abandonos reais no teste: {int(y_teste.sum())} ({y_teste.mean():.2%}).", "",
    "## Métricas principais", "",
    "| Método | ROC-AUC inscrição | Brier inscrição | MAE taxa por ação (p.p.) | MAE abandonos por ação |",
    "|---|---:|---:|---:|---:|",
]
for nome in ["modelo", "historica_global", "historica_segmentada"]:
    r = m.loc[nome]
    linhas.append(
        f"| {nome} | {r['roc_auc_inscricao']:.3f} | {r['brier_inscricao']:.4f} | "
        f"{r['mae_taxa_acao_pp']:.2f} | {r['mae_abandonos_acao']:.2f} |"
    )
linhas += [
    "", "## Diagnóstico: polos não observados no treino", "",
    "| Polo conhecido no treino? | Ações | Inscrições | MAE taxa (p.p.) |",
    "|---|---:|---:|---:|",
]
for _, r in diagnostico_polos.iterrows():
    situacao = "Não" if r["polo_nao_visto_no_treino"] else "Sim"
    linhas.append(f"| {situacao} | {int(r['acoes'])} | {int(r['inscricoes'])} | {r['mae_taxa_acao_pp']:.2f} |")
linhas += [
    "", "## Cuidados de interpretação", "",
    "- O teste serve para **avaliar**, não para alterar segmentadores, codificações ou hiperparâmetros a posteriori.",
    "- Os erros por ação são o critério prioritário para o objetivo de planeamento.",
    "- As probabilidades não representam causalidade nem certeza individual.",
    "- Para converter taxas em números de abandonos em novas ações, é necessário informar a quantidade esperada de inscrições.",
    "- Os números previstos neste teste utilizam as inscrições elegíveis observadas em cada ação histórica; "
    "não constituem uma previsão da ocupação das vagas antes das inscrições.",
    "- O alvo é o definido no ETL. Existem situações originais 'A Definir' classificadas como não abandono; "
    "esta escolha influencia a avaliação e deve ser explicitada no relatório.",
    "- As categorias de polo não vistas no treino são aceites na codificação, mas não têm efeito próprio aprendido.",
    "- Comparações com as referências históricas são descritivas; os resultados do teste não devem orientar "
    "ajustes repetidos ao modelo.",
    "", "## Ficheiros", "",
    "- `04_previsoes_inscricoes_teste_2023.csv`: probabilidades individuais e referências históricas.",
    "- `04_previsoes_acoes_teste_2023.csv`: taxas reais/previstas e erros por ação.",
    "- `04_metricas_modelo_e_referencias.csv`: métricas do modelo e dos benchmarks.",
    "- `04_calibracao_modelo.csv`: comparação de probabilidades previstas com frequências observadas.",
    "- `04_diagnostico_polos.csv`: comparação entre polos conhecidos e novos no treino.",
    "- `04_grafico_calibracao.png` e `04_grafico_taxas_por_acao.png`: gráficos de diagnóstico.",
]
(RESULTADOS / "04_relatorio_avaliacao.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")

print("7/7 | Resumo da avaliação de 2023")
print(metricas[["metodo", "roc_auc_inscricao", "brier_inscricao", "mae_taxa_acao_pp", "mae_abandonos_acao"]]
      .round(3).to_string(index=False))
print("  Diagnóstico por polos:")
print(diagnostico_polos[["polo_nao_visto_no_treino", "acoes", "inscricoes", "mae_taxa_acao_pp"]]
      .round(2).to_string(index=False))
print(f"  Resultados guardados na pasta: {RESULTADOS}")
print("  O modelo e a base geral tratada foram preservados.")
