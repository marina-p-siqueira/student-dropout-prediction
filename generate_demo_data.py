"""Generate fictional enrolments for a demonstration of the Python pipeline.

This file does not use or reproduce the original client dataset or model.
The generated data must not be used as evidence of real performance.
"""
from pathlib import Path
import random
import csv
from datetime import date, timedelta
import math

root = Path(__file__).resolve().parent
path = root / "00_Dados" / "view_cesae_atualizada_pos_publicoalvo.csv"
if path.exists():
    raise FileExistsError(f"Refusing to overwrite an existing input: {path}")
rng = random.Random(2026)
fields = ["IDInscrito", "IDAccao", "CodigoAccao", "DtInicio", "DtFim",
          "estado_accao", "accao_com_empresa", "IDSitSaida", "desfecho",
          "TotalHoras", "polo", "modalidade", "horario", "tipo_accao",
          "area", "publico_alvo", "IDProgOperacional"]
rows = []
action, enrolment = 0, 0
for year in range(2020, 2024):
    for _ in range(45):
        action += 1
        start = date(year, rng.randint(1, 7), rng.randint(1, 15))
        hours = rng.choice([80, 320, 620])
        end = start + timedelta(days=round(hours/8))
        mode = rng.choice(["Online", "Presencial"])
        site = rng.choice(["Demo A", "Demo B", "Demo C"])
        area = rng.choice(["Tema A", "Tema B", "Tema C"])
        schedule = rng.choice(["Laboral", "Pós-laboral", "Misto"])
        target = rng.choice(["Empregados", "Desempregados", "Ambos"])
        logit = -1.5 + 0.6*(mode == "Online") + 0.5*(hours == 620) + 0.3*(site == "Demo C")
        probability = 1/(1+math.exp(-logit))
        for _ in range(rng.randint(10, 25)):
            enrolment += 1
            dropout = rng.random() < probability
            rows.append([enrolment, action, f"DEMO-{action:04d}", start.isoformat(),
                         end.isoformat(), 1, 0, 5 if dropout else 7,
                         "Desistente" if dropout else "Aprovado", hours, site, mode,
                         schedule, "Demo", area, target, 1])
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(fields)
    writer.writerows(rows)
print(f"Generated {len(rows)} fictional enrolments. No original data used.")
