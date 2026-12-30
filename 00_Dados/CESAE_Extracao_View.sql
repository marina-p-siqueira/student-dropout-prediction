-- Executar após aplicar a VIEW com público-alvo do cliente.
-- CESAE | EXPORTAÇÃO DA VIEW VIGENTE EM DATAS ISO
-- Execute após aplicar a view atualizada; exporte para CSV UTF-8,
-- com cabeçalhos, sem agrupamentos e SEM filtros.
-- Cada linha deve continuar a representar uma inscrição.
SELECT
    IDInscrito,
    IDAccao,
    CodigoAccao,
    CONVERT(char(10), DtInicio, 23) AS DtInicio,
    CONVERT(char(10), DtFim, 23) AS DtFim,
    estado_accao,
    accao_com_empresa,
    IDSitSaida,
    desfecho,
    TotalHoras,
    polo,
    modalidade,
    horario,
    tipo_accao,
    area,
    publico_alvo,
    IDProgOperacional
FROM dbo.vw_abandono_inscricao
ORDER BY IDInscrito;
