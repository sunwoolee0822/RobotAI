"""페르소나 프롬프트 템플릿(YAML)에 프로필(JSON)을 채워 완성된 시스템 프롬프트를 만든다.

채우는 방식은 PatientHub의 각 client.build_sys_prompt()를 그대로 따른다
(Sahandfer/PatientHub @ 54d5c87). 한 번의 LLM 호출로 끝나는 방법만 다룬다.

실행: python -m src.persona.render_prompts
산출: outputs/persona/rendered/<method>__<idx>.txt, outputs/persona/rendered/index.csv
"""
import csv
import json

import yaml
from jinja2 import Environment

from src.paths import OUTPUTS_ROOT, REPO_ROOT

PROMPT_DIR = REPO_ROOT / "persona_prompts" / "PatientHub"
PROFILE_DIR = REPO_ROOT / "persona_prompts" / "PatientHub_profiles"
OUT_DIR = OUTPUTS_ROOT / "persona" / "rendered"

ENV = Environment(autoescape=False)


def _templates(method):
    raw = yaml.safe_load((PROMPT_DIR / f"{method}.yaml").read_text(encoding="utf-8"))["en"]
    return {k: ENV.from_string(v) for k, v in raw.items() if isinstance(v, str)}


def _profiles(method):
    return json.loads((PROFILE_DIR / f"{method}.json").read_text(encoding="utf-8"))


def render_talkDep(t, d):
    return t["sys_prompt"].render(data=d), f"BDI-II {d['bdi_score']} ({d['depression_level']})"


def render_eeyore(t, d):
    p = d.get("profile", {})
    return t["system_prompt"].render(profile=p), str(p.get("depression severity", ""))[:60]


def render_patientPsi(t, d, patient_type="plain"):
    profile = t["profile"].render(data=d)
    type_content = t["patientType"].render(patient_type=patient_type)
    conv = t["conversation"].render(data=d, patientType=patient_type, patientTypeContent=type_content)
    return profile + conv, "명시 없음 (CBT 인지 모델)"


def render_patientZero(t, d):
    return t["sys_prompt"].render(data=d), d["metadata"].get("disease_name", "")


def render_psyche(t, d):
    mfc = json.dumps(d, ensure_ascii=False, indent=2)
    return t["system_prompt"].render(data={"mfc": mfc}), "MFC 프로필 안의 진단명"


RENDERERS = {
    "talkDep": render_talkDep,
    "eeyore": render_eeyore,
    "patientPsi": render_patientPsi,
    "patientZero": render_patientZero,
    "psyche": render_psyche,
}


def render_all():
    """[(method, idx, depression_info, prompt_text), ...]"""
    out = []
    for method, fn in RENDERERS.items():
        t = _templates(method)
        for idx, d in enumerate(_profiles(method)):
            text, dep = fn(t, d)
            out.append((method, idx, dep, text))
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for method, idx, dep, text in render_all():
        path = OUT_DIR / f"{method}__{idx}.txt"
        path.write_text(text, encoding="utf-8")
        rows.append([method, idx, dep, len(text.split()), path.relative_to(REPO_ROOT)])
    with open(OUT_DIR / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "profile_idx", "depression_info", "prompt_words", "path"])
        w.writerows(rows)
    print(f"{len(rows)}개 프롬프트 → {OUT_DIR}")


if __name__ == "__main__":
    main()
