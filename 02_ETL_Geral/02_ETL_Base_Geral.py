# -*- coding: utf-8 -*-
"""ETL geral CESAE Digital — versão didática (sem classes).

Entrada:  00_Dados/view_cesae_atualizada_pos_publicoalvo.csv
Saída:    02_ETL_Geral/base_geral_tratada.csv
Auditoria: 02_ETL_Geral/relatorio_auditoria_etl.md e auditoria/*.csv

Uma linha por inscrição. Não cria treino/teste nem modifica público-alvo SQL.
"""
from pathlib import Path
import re
import unicodedata
import pandas as pd

# -------------------------------------------------------------------------
# 1. CONFIGURAÇÕES: regras de negócio decididas com o cliente / equipa
# -------------------------------------------------------------------------
PASTA = Path(__file__).resolve().parent
ORIGEM = PASTA.parent / "00_Dados" / "view_cesae_atualizada_pos_publicoalvo.csv"
SAIDA = PASTA
AUDITORIA = PASTA / "auditoria"
SAIDA.mkdir(parents=True, exist_ok=True)
AUDITORIA.mkdir(parents=True, exist_ok=True)

# Data de corte: hipótese metodológica baseada no nome do backup; não é
# confirmação da data da última atualização operacional.
DATA_CORTE = pd.Timestamp("2024-07-10")
LIMITE_CURTA = 150  # horas < 150 = curta
LIMITE_LONGA = 550  # horas > 550 = longa; de 150 a 550 = média

# -------------------------------------------------------------------------
# 2. FUNÇÕES PEQUENAS PARA COMPARAÇÕES
# -------------------------------------------------------------------------
def texto_chave(valor):
    """Permite comparar textos sem confundir maiúsculas, acentos e espaços."""
    if pd.isna(valor):
        return ""
    texto = unicodedata.normalize("NFKD", str(valor))
    texto = texto.encode("ascii", "ignore").decode("ascii")
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip().casefold()


def converter_data(coluna):
    """Interpreta ISO AAAA-MM-DD ou o formato MM/DD/AAAA do CSV original."""
    texto = coluna.astype("string").str.strip()
    iso = pd.to_datetime(texto, format="%Y-%m-%d", errors="coerce")
    americano = pd.to_datetime(texto, format="%m/%d/%Y", errors="coerce")
    return iso.fillna(americano)


# -------------------------------------------------------------------------
# 3. LER A VIEW ORIGINAL (UMA INSCRIÇÃO POR LINHA)
# -------------------------------------------------------------------------
print("1/7 | Ler a view e validar o identificador")
if not ORIGEM.exists():
    raise FileNotFoundError(f"Falta o CSV da view: {ORIGEM}")

original = pd.read_csv(ORIGEM, encoding="utf-8-sig", low_memory=False)
COLUNAS_VIEW = [
    "IDInscrito", "IDAccao", "CodigoAccao", "DtInicio", "DtFim",
    "estado_accao", "accao_com_empresa", "IDSitSaida", "desfecho",
    "TotalHoras", "polo", "modalidade", "horario", "tipo_accao",
    "area", "publico_alvo", "IDProgOperacional",
]

faltam = [col for col in COLUNAS_VIEW if col not in original.columns]
if faltam:
    raise ValueError("Colunas em falta na view: " + ", ".join(faltam))
if original["IDInscrito"].isna().any() or original["IDInscrito"].duplicated().any():
    raise ValueError("A view deve ter exatamente uma linha por IDInscrito.")

# Manter apenas as 17 colunas oficiais, na ordem original.
original = original[COLUNAS_VIEW].copy()
print(f"View: {len(original):,} inscrições, {original.IDAccao.nunique():,} ações.")

# -------------------------------------------------------------------------
# 4. LIMPEZA DE TEXTO, DATAS E POLOS
# -------------------------------------------------------------------------
print("2/7 | Limpar os textos e classificar os polos")
dados = original.copy()  # O CSV de origem nunca é modificado.

CAMPOS_TEXTO = ["CodigoAccao", "desfecho", "polo", "modalidade", "horario",
                "tipo_accao", "area", "publico_alvo"]
for campo in CAMPOS_TEXTO:
    dados[campo] = dados[campo].astype("string")
    dados[campo] = dados[campo].str.replace(r"\s+", " ", regex=True).str.strip()

# O nome original é mantido para mostrar exatamente o que foi alterado.
dados["polo_original"] = dados["polo"].copy()

# Regra POLO-01: padronizar apenas o PREFIXO CESAE e espaços após o hífen.
# Ex.: 'Cesae - Leça' -> 'CESAE - Leça'; 'CESAE  -  Porto' -> 'CESAE - Porto'.
# NÃO expandir 'Leça' para 'Leça da Palmeira' sem designação oficial na fonte.
dados["polo"] = dados["polo"].str.replace(
    r"(?i)^cesae\s*-\s*", "CESAE - ", regex=True
)

# Datas da ação: 'DtInicio'/'DtFim', não datas de cada formando.
dados["DtInicio"] = converter_data(dados["DtInicio"])
dados["DtFim"] = converter_data(dados["DtFim"])
dados["AnoInicio"] = dados["DtInicio"].dt.year
dados["AnoFim"] = dados["DtFim"].dt.year

# Regra HORAS-01: guardar o valor original; zero não é 'A Definir'.
dados["TotalHoras_fonte"] = dados["TotalHoras"].copy()
texto_horas = dados["TotalHoras_fonte"].map(texto_chave)
horas_desconhecidas = dados["TotalHoras_fonte"].isna() | texto_horas.isin(["", "a definir"])
dados["TotalHoras"] = pd.to_numeric(dados["TotalHoras"], errors="coerce")
dados["IDSitSaida"] = pd.to_numeric(dados["IDSitSaida"], errors="coerce")

# -------------------------------------------------------------------------
# 5. PÚBLICO-ALVO: A VIEW SQL É A FONTE DE VERDADE
# -------------------------------------------------------------------------
print("3/7 | Preservar público-alvo validado na view SQL")
dados["publico_alvo_view"] = dados["publico_alvo"].copy()
# Não recalcular a classificação: a view SQL é a fonte de verdade.
# A única exclusão por público-alvo acontece no F11, por decisão do cliente.
# Coluna de auditoria mantida por compatibilidade com a versão anterior.
dados["publico_alvo_reclassificado"] = 0

# -------------------------------------------------------------------------
# 6. ALVO E CATEGORIAS DE DURAÇÃO/MODALIDADE (REGRAS FECHADAS)
# -------------------------------------------------------------------------
print("4/7 | Aplicar desfecho, duração e modalidade")

# ALVO-01: 5 Desistente, 6 Reprovado, 9 Não Compareceu -> 1.
# ALVO-02: 7 Aprovado, 1 Seleccionado -> 0.
# ALVO-03: 0 A Definir em ação terminada até 10/07/2024 -> 0.
# Esta definição foi acordada com o cliente; não é uma regra em aberto.
acao_terminada = dados["DtFim"].le(DATA_CORTE)
e_abandono = dados["IDSitSaida"].isin([5, 6, 9])
e_conclusao = dados["IDSitSaida"].isin([7, 1])
a_definir_concluido = dados["IDSitSaida"].eq(0) & acao_terminada
dados["abandono"] = pd.Series(pd.NA, index=dados.index, dtype="Int64")
dados.loc[e_abandono, "abandono"] = 1
dados.loc[e_conclusao | a_definir_concluido, "abandono"] = 0
dados["abandono_imputado"] = a_definir_concluido.astype(int)
dados["conclusao_imputada"] = dados["IDSitSaida"].eq(1).astype(int)

horas = dados["TotalHoras"]
mod_original = dados["modalidade"].map(texto_chave)
hor_original = dados["horario"].map(texto_chave)
tipo_original = dados["tipo_accao"].map(texto_chave)
polo_original = dados["polo_original"].map(texto_chave)

# DUR-01: o número de horas válido tem PRIORIDADE sobre qualquer inferência.
# Curta < 150; Média 150 a 550 inclusive; Longa > 550.
dados["escalao_duracao"] = "Por classificar"
dados.loc[horas.eq(0), "escalao_duracao"] = "Sem horas"
dados.loc[horas.lt(0), "escalao_duracao"] = "Horas inválidas"
dados.loc[horas.gt(0) & horas.lt(LIMITE_CURTA), "escalao_duracao"] = "Curta"
dados.loc[horas.ge(LIMITE_CURTA) & horas.le(LIMITE_LONGA), "escalao_duracao"] = "Média"
dados.loc[horas.gt(LIMITE_LONGA), "escalao_duracao"] = "Longa"

# MOD-01: 'Presencial' mantém-se Presencial. Outras modalidades definidas
# (E Learning, B Learning, Online, A Distância) são agrupadas em Online.
e_presencial = mod_original.eq("presencial")
modalidade_desconhecida = mod_original.isin(["a definir", "", "sem informacao"])
# Apenas modalidades reconhecidas: não converter uma nova designação desconhecida
# em Online por exclusão lógica.
MODALIDADES_ONLINE = {"online", "e learning", "e-learning", "a distancia", "b learning", "b-learning"}
e_online = mod_original.isin(MODALIDADES_ONLINE)
modalidade_desconhecida = modalidade_desconhecida | ~(e_presencial | e_online)

# DUR-02: se as HORAS forem 'A Definir'/nulas:
# Presencial -> escalão Longa; Online -> escalão Curta.
# Não substituir o número de horas original.
inferir_longa = horas_desconhecidas & e_presencial
inferir_curta = horas_desconhecidas & e_online
dados.loc[inferir_longa, "escalao_duracao"] = "Longa"
dados.loc[inferir_curta, "escalao_duracao"] = "Curta"
dados["duracao_imputada"] = (inferir_longa | inferir_curta).astype(int)

# MOD-02: se a MODALIDADE estiver 'A Definir', inferir pelas horas:
# Escalão Longa -> Presencial; Curta -> Online; Média -> não inferir.
inferir_presencial = modalidade_desconhecida & dados["escalao_duracao"].eq("Longa")
inferir_online = modalidade_desconhecida & dados["escalao_duracao"].eq("Curta")
dados["modalidade_agrupada"] = "Por classificar"
dados.loc[e_presencial | inferir_presencial, "modalidade_agrupada"] = "Presencial"
dados.loc[e_online | inferir_online, "modalidade_agrupada"] = "Online"
dados["modalidade_imputada"] = (inferir_presencial | inferir_online).astype(int)

# Conferências: nenhuma imputação pode sobrescrever horas conhecidas,
# converter zero em desconhecido ou criar ambas inferências do nada.
assert not (horas.eq(0) & dados["duracao_imputada"].eq(1)).any()
assert not (horas.gt(0) & dados["duracao_imputada"].eq(1)).any()
assert not (dados["modalidade_imputada"].eq(1) & dados["duracao_imputada"].eq(1)).any()

# -------------------------------------------------------------------------
# 7. ONZE FILTROS DE ELEGIBILIDADE (SEM TREINO/TESTE)
# -------------------------------------------------------------------------
print("5/7 | Aplicar os onze filtros de elegibilidade")

# Cada filtro é aplicado em ordem, apenas aos registos restantes.
# Assim, cada exclusão é contada uma única vez.
condicoes = [
    ("F01 | Fora Formação-Ação", ~polo_original.eq("formacao-acao")),
    ("F02 | Sem empresa associada", pd.to_numeric(dados["accao_com_empresa"], errors="coerce").eq(0)),
    ("F03 | Horas positivas ou duração inferida", horas.gt(0) | dados["duracao_imputada"].eq(1)),
    ("F04 | Datas válidas e coerentes", dados["DtInicio"].notna() & dados["DtFim"].notna() & dados["DtFim"].ge(dados["DtInicio"])),
    ("F05 | Apenas ações ativas", pd.to_numeric(dados["estado_accao"], errors="coerce").eq(1)),
    ("F06 | Ação terminada até 10/07/2024", dados["DtFim"].le(DATA_CORTE)),
    ("F07 | Horário conhecido", ~hor_original.isin(["a definir", "", "sem informacao"])),
    ("F08 | Tipo de ação conhecido", ~tipo_original.isin(["a definir", "", "sem informacao"])),
    ("F09 | Modalidade classificada", dados["modalidade_agrupada"].ne("Por classificar")),
    ("F10 | Desfecho conhecido (0 ou 1)", dados["abandono"].notna()),
    # F11: decisão posterior do cliente. Não modificar a classificação da view;
    # excluir apenas as inscrições cujo público-alvo seja Colaboradores CESAE.
    ("F11 | Excluir Colaboradores CESAE", ~dados["publico_alvo"].map(texto_chave).eq("colaboradores cesae")),
]

manter = pd.Series(True, index=dados.index)
resultado_filtros = []
acoes_antes = int(dados["IDAccao"].nunique())
for nome, condicao in condicoes:
    antes = int(manter.sum())
    condicao = condicao.fillna(False)
    removidos = int((manter & ~condicao).sum())
    manter = manter & condicao
    depois = int(manter.sum())
    acoes_depois = int(dados.loc[manter, "IDAccao"].nunique())
    resultado_filtros.append({
        "filtro": nome, "antes_n": antes, "excluidas_n": removidos,
        "acoes_antes_n": acoes_antes,
        "acoes_removidas_n": acoes_antes - acoes_depois,
        "excluidas_pct_etapa": round(100 * removidos / antes, 2) if antes else 0,
        "restantes_n": depois,
        "restantes_pct_origem": round(100 * depois / len(original), 2),
        "acoes_restantes_n": acoes_depois,
    })
    print(f"  {nome}: -{removidos} inscrições / -{acoes_antes - acoes_depois} ações -> {depois} inscrições")
    acoes_antes = acoes_depois

pd.DataFrame(resultado_filtros).to_csv(
    AUDITORIA / "02_filtros_e_impacto.csv", index=False, encoding="utf-8-sig"
)
base = dados.loc[manter].copy()

# -------------------------------------------------------------------------
# 8. CONFERÊNCIAS ESSENCIAIS
# -------------------------------------------------------------------------
print("6/7 | Validar a base tratada")

# Nunca pode desaparecer a correspondência entre inscrição e ação.
if not base["IDInscrito"].is_unique:
    raise ValueError("Existem IDs de inscrição repetidos.")
ids_origem = original.set_index("IDInscrito")["IDAccao"]
ids_final = base.set_index("IDInscrito")["IDAccao"]
if not ids_final.equals(ids_origem.loc[ids_final.index]):
    raise ValueError("A relação entre inscrição e ação foi alterada.")

# Regras fundamentais da base elegível.
if not base["abandono"].isin([0, 1]).all():
    raise ValueError("A variável abandono contém valores não permitidos.")
if not (base["DtFim"].ge(base["DtInicio"]) & base["DtFim"].le(DATA_CORTE)).all():
    raise ValueError("Existem datas incompatíveis com os critérios.")
if base["TotalHoras"].le(0).any():
    raise ValueError("Existem horas nulas ou negativas na base elegível.")
if not base["publico_alvo"].equals(base["publico_alvo_view"]):
    raise ValueError("O público-alvo foi alterado face à view SQL.")
if base["publico_alvo"].map(texto_chave).eq("colaboradores cesae").any():
    raise ValueError("O filtro F11 não excluiu todos os Colaboradores CESAE.")

# Cada IDAccao deve ter os mesmos atributos para todas as inscrições.
ATRIBUTOS_ACAO = ["CodigoAccao", "DtInicio", "DtFim", "polo", "area",
                 "TotalHoras", "tipo_accao", "modalidade_agrupada",
                 "horario", "escalao_duracao", "publico_alvo"]
problemas_acao = []
for campo in ATRIBUTOS_ACAO:
    diferentes = base.groupby("IDAccao")[campo].nunique(dropna=False)
    if (diferentes > 1).any():
        problemas_acao.append(campo)
if problemas_acao:
    raise ValueError("Campos divergentes na mesma ação: " + ", ".join(problemas_acao))

# -------------------------------------------------------------------------
# 9. GUARDAR A BASE GERAL (SEM PREPARAÇÃO PARA MODELOS)
# -------------------------------------------------------------------------
base["inscricoes_elegiveis_acao"] = base.groupby("IDAccao")["IDInscrito"].transform("size")
COLUNAS_GERAL = [
    "IDInscrito", "IDAccao", "CodigoAccao", "DtInicio", "DtFim",
    "AnoInicio", "AnoFim", "estado_accao", "accao_com_empresa",
    "IDProgOperacional", "polo_original", "polo", "area", "tipo_accao",
    "modalidade", "modalidade_agrupada", "horario", "TotalHoras_fonte",
    "TotalHoras", "escalao_duracao", "publico_alvo_view", "publico_alvo",
    "publico_alvo_reclassificado", "IDSitSaida", "desfecho", "abandono",
    "abandono_imputado", "conclusao_imputada", "modalidade_imputada",
    "duracao_imputada", "inscricoes_elegiveis_acao",
]
base[COLUNAS_GERAL].to_csv(
    SAIDA / "base_geral_tratada.csv", index=False, encoding="utf-8-sig",
    date_format="%Y-%m-%d"
)

# -------------------------------------------------------------------------
# 10. AUDITORIA RESUMIDA: UM CSV DE FILTROS E UM RELATÓRIO LEGÍVEL
# -------------------------------------------------------------------------
print("7/7 | Guardar resumo da auditoria")
indicadores = {
    "Inscrições na origem": len(original),
    "Ações na origem": original["IDAccao"].nunique(),
    "Inscrições finais": len(base),
    "Ações finais": base["IDAccao"].nunique(),
    "Inscrições Colaboradores CESAE excluídas no F11": next(
        x["excluidas_n"] for x in resultado_filtros if x["filtro"].startswith("F11")
    ),
    "Colaboradores CESAE restantes": base["publico_alvo"].map(texto_chave).eq("colaboradores cesae").sum(),
    "Inscrições com polo normalizado": (base["polo_original"] != base["polo"]).fillna(False).sum(),
    "Modalidades inferidas": base["modalidade_imputada"].sum(),
    "Durações inferidas": base["duracao_imputada"].sum(),
    "Público-alvo alterado em Python": base["publico_alvo_reclassificado"].sum(),
    "Público-alvo Por classificar": base["publico_alvo"].eq("Por classificar").sum(),
    "Desfecho 0 (A Definir) classificado como não abandono": base["abandono_imputado"].sum(),
    "Abandonos": base["abandono"].sum(),
    "Taxa de abandono (%)": round(base["abandono"].mean() * 100, 2),
    "IDs de inscrição duplicados": base["IDInscrito"].duplicated().sum(),
    "Datas inválidas": (base["DtInicio"].isna() | base["DtFim"].isna()).sum(),
    "Horas não positivas": base["TotalHoras"].le(0).sum(),
    "Modalidade Por classificar": base["modalidade_agrupada"].eq("Por classificar").sum(),
}
pd.DataFrame(indicadores.items(), columns=["indicador", "valor"]).to_csv(
    AUDITORIA / "03_resumo_qualidade.csv", index=False, encoding="utf-8-sig"
)

# Os desfechos são guardados em tabela simples para consulta/auditoria.
desfechos = base.groupby(["IDSitSaida", "desfecho", "abandono"], dropna=False).size()
desfechos.reset_index(name="inscricoes").to_csv(
    AUDITORIA / "04_distribuicao_desfechos.csv", index=False, encoding="utf-8-sig"
)

relatorio = [
    "# Relatório de auditoria do ETL geral", "",
    "Data de corte: 10/07/2024 (premissa metodológica, não atualização confirmada).", "",
    "## Resumo", "",
]
for nome, valor in indicadores.items():
    relatorio.append(f"- {nome}: {valor}")
relatorio += ["", "## Filtros sequenciais", "",
             "| Filtro | Excluídas | Restantes | Ações removidas | Ações restantes |",
             "|---|---:|---:|---:|---:|"]
for item in resultado_filtros:
    relatorio.append(
        f"| {item['filtro']} | {item['excluidas_n']} | {item['restantes_n']} | "
        f"{item['acoes_removidas_n']} | {item['acoes_restantes_n']} |"
    )
relatorio += ["", "## Validações", "",
             "- IDs únicos e relação inscrição-ação preservada: OK",
             "- Datas, horas e variável de abandono: OK",
             "- Público-alvo igual à view SQL: OK",
             "- Atributos consistentes dentro de cada ação: OK",
             "", "Os ficheiros de auditoria guardam contagens por filtro, indicadores e desfechos."]
(SAIDA / "relatorio_auditoria_etl.md").write_text("\n".join(relatorio) + "\n", encoding="utf-8")

print(f"Concluído: {len(base)} inscrições e {base['IDAccao'].nunique()} ações.")
print("Consultar os ficheiros na pasta 02_ETL_Geral.")
