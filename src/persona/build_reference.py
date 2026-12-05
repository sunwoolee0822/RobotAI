"""우울하지 않은 보통 사람의 글을 metrics.py 입력 형식(JSONL)으로 만든다.

- NUS SMS Corpus: 실제 문자. 싱가포르식 영어가 대부분이라 미국 출신 발신자만 쓴다.
  한 묶음(conv_id) = 발신자 한 명.
- DailyDialog: 영어 학습용 일상 대화. 무작위로 뽑은 대화의 모든 발화. 한 묶음 = 대화 하나.

실행: python -m src.persona.build_reference
산출: data/persona/human/reference.jsonl
"""
import glob
import json
import random
import xml.etree.ElementTree as ET

import pandas as pd

from src.paths import DATA_ROOT

HUMAN = DATA_ROOT / "persona" / "human"
N_DAILYDIALOG = 2000
SEED = 0


def nus_sms_us():
    path = glob.glob(str(HUMAN / "nus_sms" / "xml" / "*.xml"))[0]
    for m in ET.parse(path).getroot().findall("message"):
        profile = m.find("source").find("userProfile")
        text = (m.findtext("text") or "").strip()
        if profile.findtext("country") in ("United States", "USA") and text:
            yield {"group": "NUS SMS\n(US texts)", "conv_id": f"sms{profile.findtext('userID')}", "text": text}


def dailydialog():
    df = pd.read_parquet(HUMAN / "dailydialog" / "train.parquet")
    for i in random.Random(SEED).sample(range(len(df)), N_DAILYDIALOG):
        for utt in df.dialog.iloc[i]:
            if utt.strip():
                yield {"group": "DailyDialog", "conv_id": f"dd{i}", "text": utt.strip()}


def main():
    rows = list(nus_sms_us()) + list(dailydialog())
    out = HUMAN / "reference.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for g in dict.fromkeys(r["group"] for r in rows):
        sub = [r for r in rows if r["group"] == g]
        print(g.replace("\n", " "), "발화", len(sub), "묶음", len({r["conv_id"] for r in sub}))
    print("→", out)


if __name__ == "__main__":
    main()
