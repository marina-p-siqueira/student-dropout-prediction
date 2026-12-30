-- PUBLIC REFERENCE ONLY: not a deployable copy of the client view.
-- CESAE | VIEW OFICIAL ATUALIZADA PARA A BASE GERAL | 11-11-2026
-- Public extract: the original client-specific mapping has been removed.
-- O mapeamento por candidatura tem prioridade sobre as regras anteriores.
-- Mantém 17 colunas, a mesma granularidade e todas as ligações existentes.
-- Apenas consulta/alteração da VIEW; não modifica as tabelas originais.
-- A VIEW mantém o universo bruto. Filtros de elegibilidade no ETL Python.
-- NOTA: executar no SQL Server; testes locais foram feitos com CSV exportado.
CREATE OR ALTER VIEW dbo.vw_abandono_inscricao AS
SELECT
    i.IDInscrito,
    a.IDAccao,
    a.AccaoCODIGO                          AS CodigoAccao,        -- placeholder, a confirmar
    a.DtInicio,
    a.DtFim,
    a.Estado                               AS estado_accao,       -- 1 = ativa, 0 = inativa
    CASE WHEN LTRIM(RTRIM(ISNULL(a.IDEmpresa, ''))) NOT IN ('', '0')
         THEN 1 ELSE 0 END                 AS accao_com_empresa,  -- formação à medida: filtrar

    -- desfecho (a regra do abandono fica em Python)
    i.IDSitSaida,
    s.Designacao                           AS desfecho,

    -- duração (os escalões ficam em Python)
    a.TotalHoras,

    -- segmentos
    p.Designacao                           AS polo,
    mo.Designacao                          AS modalidade,         -- original; a modalidade agrupada fica em Python
    th.Designacao                          AS horario,
    ta.Designacao                          AS tipo_accao,
    CASE WHEN a.IDArea <> 0 THEN ar.Designacao
         WHEN a.IDAreaCIME NOT IN ('0', '000') AND ac.Designacao IS NOT NULL THEN ac.Designacao
         ELSE ar.Designacao END            AS area,

    -- PUBLICO-ALVO: prioridade absoluta ao mapeamento EXATO da candidatura
    -- definido pelo cliente (mapeamento privado omitido).
    -- Sem correspondência na lista, manter as regras SQL anteriores como fallback.
    -- Nunca inferir 'Ambos' apenas porque o nome contém "Empregados e Desempregados".
    CASE
        WHEN pc.publico_alvo_cliente IS NOT NULL THEN pc.publico_alvo_cliente
        WHEN m.Destinatarios LIKE '%DLD%'
          OR m.Destinatarios LIKE '%desempregados%' THEN N'Desempregados'
        -- Private recipient-name fallback omitted.
        -- Private application-name fallback omitted.
        -- Private application-name fallback omitted.
        ELSE N'Por classificar'
    END AS publico_alvo,

    c.IDProgOperacional                                           -- financiamento: em backlog
FROM dbo.Inscrito i
JOIN dbo.Accao a            ON a.IDAccao = i.IDAccao
JOIN dbo.AuxSitSaida s      ON s.IDSitSaida = i.IDSitSaida
LEFT JOIN (SELECT IDCentroPolo, MIN(Designacao) AS Designacao
           FROM dbo.CentroPolo GROUP BY IDCentroPolo) p ON p.IDCentroPolo = a.IDCentroPolo
LEFT JOIN dbo.AuxModalidade mo  ON mo.IDModalidade = a.IDModalidade
LEFT JOIN dbo.AuxTipoHorario th ON th.IDTipoHorario = a.IDTipoHorario
LEFT JOIN dbo.AuxTipoAccao ta   ON ta.IDTipoAccao = a.IDTipoAccao
LEFT JOIN dbo.AuxArea ar        ON ar.IDArea = a.IDArea
LEFT JOIN dbo.AuxAreaCIME ac    ON ac.IDAreaCIME = a.IDAreaCIME
LEFT JOIN dbo.Candidatura c     ON c.IDCandidatura = a.IDCandidatura
-- Tabela de regras fornecidas pelo cliente (sem criar nem modificar tabelas físicas).
-- COLLATE CI_AI: ignora diferenças de maiúsculas/minúsculas e acentos.
-- LTRIM/RTRIM: ignora espaços no início e fim.
LEFT JOIN (
    SELECT nome_candidatura, publico_alvo_cliente
    FROM (VALUES
        -- Illustrative entry only. The client-specific mapping is not public.
        (N'DEMO_APPLICATION', N'Empregados')
    ) AS r(nome_candidatura, publico_alvo_cliente)
) pc
    ON LTRIM(RTRIM(c.Designacao)) COLLATE Latin1_General_CI_AI
     = pc.nome_candidatura COLLATE Latin1_General_CI_AI
LEFT JOIN dbo.ProgOperacionalMedida m
       ON m.IDProgOperacional = c.IDProgOperacional
      AND m.IDMedidaTipologia = c.IDMedidaTipologia;
GO

-- VERIFICAÇÃO 1: unicidade e preservação da granularidade
SELECT COUNT(*) AS total_linhas,
       COUNT(DISTINCT IDInscrito) AS total_inscricoes_unicas
FROM dbo.vw_abandono_inscricao;

-- VERIFICAÇÃO 2: perfil da classificação (aqui é a VIEW INTEIRA,
-- não a base elegível que será filtrada pelo ETL Python)
SELECT publico_alvo,
       COUNT(*) AS inscricoes,
       COUNT(DISTINCT IDAccao) AS acoes
FROM dbo.vw_abandono_inscricao
GROUP BY publico_alvo
ORDER BY inscricoes DESC;
-- VERIFICAÇÃO 3: conferir as candidaturas sem regra de cliente (opcional).
-- Não exige alterações na view. A classificação de fallback permanece visível.
SELECT
    c.Designacao AS candidatura,
    v.publico_alvo,
    COUNT(DISTINCT v.IDInscrito) AS inscricoes
FROM dbo.vw_abandono_inscricao v
JOIN dbo.Accao a ON a.IDAccao = v.IDAccao
LEFT JOIN dbo.Candidatura c ON c.IDCandidatura = a.IDCandidatura
GROUP BY c.Designacao, v.publico_alvo
ORDER BY c.Designacao, v.publico_alvo;
