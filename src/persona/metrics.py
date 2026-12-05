"""발화 텍스트에 대해 우울 언어 지표와 챗봇 구분 지표를 계산하고 막대그래프로 그린다.

입력 JSONL 한 줄 = 발화 하나: {"group": 막대 이름, "conv_id": 대화 ID, "text": 발화}
오차막대는 대화 단위 평균의 95% 신뢰구간(같은 대화의 발화는 서로 독립이 아니므로).

실행 예:
  python -m src.persona.metrics --from-eeyore            # Eeyore 프로필에 든 실제 인간 대화로 시험
  python -m src.persona.metrics --input gen.jsonl --name run1
산출: outputs/persona/metrics/<name>_{utterances.csv,summary.csv,bars.png}
"""
import argparse
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.paths import OUTPUTS_ROOT, REPO_ROOT

LEXICON = REPO_ROOT / "persona_prompts" / "lexicons" / "vader_lexicon.txt"
EEYORE = REPO_ROOT / "persona_prompts" / "PatientHub_profiles" / "eeyore.json"
OUT_DIR = OUTPUTS_ROOT / "persona" / "metrics"

FIRST_PERSON = {"i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll", "im", "ive"}
# Al-Mosaiwi & Johnstone (2018) 절대어 19개
ABSOLUTIST = {
    "absolutely", "all", "always", "complete", "completely", "constant", "constantly",
    "definitely", "entire", "ever", "every", "everyone", "everything", "full", "must",
    "never", "nothing", "totally", "whole",
}
# VADER가 긍정어로 치지만 채팅에서는 대부분 감정과 무관하게 쓰이는 단어 ("I feel like ...")
VALENCE_EXCLUDE = {"like"}
WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
STAGE_RE = re.compile(r"\*[^*\n]{1,80}\*")
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF☀-➿]|[:;=][-']?[)(DPp/\\|]")

# (열 이름, 그래프 제목, 종류)
METRICS = [
    ("i_per100", "1st-person singular / 100 words", "depression"),
    ("neg_per100", "negative emotion words / 100 words", "depression"),
    ("pos_per100", "positive emotion words / 100 words", "depression"),
    ("abs_per100", "absolutist words / 100 words", "depression"),
    ("n_words", "words per utterance", "chatbot"),
    ("stage_dir", "has *action* stage direction (share)", "chatbot"),
    ("lower_start", "starts with lowercase (share)", "chatbot"),
    ("no_end_punct", "no final punctuation (share)", "chatbot"),
    ("comma_per100", "commas / 100 words", "chatbot"),
    ("emoji", "has emoji or emoticon (share)", "chatbot"),
]


def load_valence():
    """VADER 사전에서 알파벳 단어만. 값이 -1 이하면 부정, +1 이상이면 긍정으로 센다."""
    neg, pos = set(), set()
    for line in LEXICON.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 2 or not WORD_RE.fullmatch(parts[0]) or parts[0] in VALENCE_EXCLUDE:
            continue
        v = float(parts[1])
        if v <= -1:
            neg.add(parts[0])
        elif v >= 1:
            pos.add(parts[0])
    return neg, pos


def measure(text, neg, pos):
    raw = text.strip()
    words = WORD_RE.findall(raw.lower().replace("’", "'"))
    n = len(words)
    per100 = (lambda c: 100 * c / n) if n else (lambda c: float("nan"))
    # *sighs* 같은 지문은 따로 세고, 첫 글자·끝 구두점 판단에서는 뺀다
    spoken = STAGE_RE.sub(" ", raw).strip()
    first_alpha = next((c for c in spoken if c.isalpha()), "")
    return {
        "i_per100": per100(sum(w in FIRST_PERSON for w in words)),
        "neg_per100": per100(sum(w in neg for w in words)),
        "pos_per100": per100(sum(w in pos for w in words)),
        "abs_per100": per100(sum(w in ABSOLUTIST for w in words)),
        "n_words": n,
        "stage_dir": float(bool(STAGE_RE.search(raw))),
        "lower_start": float(first_alpha.islower()) if first_alpha else float("nan"),
        "no_end_punct": float(spoken[-1] not in ".!?") if spoken else float("nan"),
        "comma_per100": per100(raw.count(",")),
        "emoji": float(bool(EMOJI_RE.search(raw))),
    }


def eeyore_records():
    """Eeyore 프로필에 딸린 실제 대화(ESConv, Reddit). assistant = 도움을 구하는 사람."""
    role_name = {"assistant": "help-seeker", "user": "supporter"}
    for i, conv in enumerate(json.loads(EEYORE.read_text(encoding="utf-8"))):
        src = "ESConv" if conv["source"] == "ESC" else "Reddit"
        for m in conv["conversation"]:
            if m["role"] in role_name:
                yield {"group": f"{src}\n{role_name[m['role']]}", "conv_id": f"eeyore{i}", "text": m["content"]}


def gen_records(path, group_by, where, add_human):
    """generate.py 산출물을 읽어 막대 이름(group)을 붙인다.

    group_by: 막대를 나누는 열 이름들.  where: {열: 값} 조건에 맞는 줄만.
    add_human: 갈아끼운 자리의 원래 사람 대답을 condition="human" 막대로 추가.
    """
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows = [r for r in rows if all(str(r.get(k)) == v for k, v in where.items())]
    if add_human:
        seen, humans = set(), []
        for r in rows:
            key = (r["conv_id"], r["turn"])
            if key not in seen:
                seen.add(key)
                humans.append({**r, "condition": "human", "text": r["human_text"],
                               **({"bar": "human"} if "bar" in r else {})})
        rows = humans + rows
    # 막대 순서: 각 열에서 값이 처음 나온 순서대로
    order = {k: {} for k in group_by}
    if "bar" in order:  # dailydialog 실험의 막대 순서
        names = ["human", "plain"] + [f"{m}\n{lv}" for m in ("TalkDep", "Eeyore")
                                      for lv in ("Minimal", "Mild", "Moderate", "Severe")]
        order["bar"] = {n: i for i, n in enumerate(names)}
    if "level" in order:  # 우울 단계는 약한 것부터
        order["level"] = {"Minimal": 0, "Mild": 1, "Moderate": 2, "Severe": 3}
    for r in rows:
        for k in group_by:
            order[k].setdefault(r[k], len(order[k]))
    rows.sort(key=lambda r: tuple(order[k][r[k]] for k in group_by))
    for r in rows:
        r["group"] = "\n".join(str(r[k]) for k in group_by)
    return rows


def summarize(utt):
    """대화 단위 평균을 낸 뒤 group별 평균과 95% 신뢰구간 반폭."""
    cols = [m[0] for m in METRICS]
    conv = utt.groupby(["group", "conv_id"], sort=False)[cols].mean().reset_index()
    g = conv.groupby("group", sort=False)[cols]
    mean, sem, n = g.mean(), g.sem(), g.size().rename("n_conv")
    return mean, 1.96 * sem, n


def plot(mean, ci, n, path):
    fig, axes = plt.subplots(2, 5, figsize=(max(20, 5 * 0.75 * len(mean)), 8))
    x = range(len(mean))
    labels = [f"{g}\n(n={n[g]})" for g in mean.index]
    for ax, (col, title, kind) in zip(axes.ravel(), METRICS):
        color = "#b5544a" if kind == "depression" else "#4a7ab5"
        err = ci[col].fillna(0)
        lower = err.clip(upper=mean[col])  # 비율·횟수는 0 아래로 내려갈 수 없다
        ax.bar(x, mean[col], yerr=[lower, err], color=color, capsize=3)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("red: depression language markers / blue: chatbot-distinguishing markers "
                 "(bars = mean of conversation means, error = 95% CI)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="JSONL: group, conv_id, text")
    ap.add_argument("--from-eeyore", action="store_true", help="Eeyore 프로필의 실제 대화로 시험")
    ap.add_argument("--group-by", help="generate.py 산출물일 때 막대를 나눌 열들, 쉼표로 구분 (예: source,condition)")
    ap.add_argument("--where", action="append", default=[], help="열=값 조건 (여러 번 가능)")
    ap.add_argument("--add-human", action="store_true", help="짝지어진 사람 대답을 human 막대로 추가")
    ap.add_argument("--extra", help="group, conv_id, text가 든 JSONL을 막대로 추가 (build_reference.py 산출물)")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    if args.from_eeyore:
        records, name = list(eeyore_records()), args.name or "eeyore_human"
    elif args.input and args.group_by:
        where = dict(w.split("=", 1) for w in args.where)
        records = gen_records(args.input, args.group_by.split(","), where, args.add_human)
        if args.extra:  # 기준선(보통 사람 글)을 앞쪽 막대로 추가
            with open(args.extra, encoding="utf-8") as f:
                records = [json.loads(line) for line in f if line.strip()] + records
        name = args.name or "run"
    elif args.input:
        with open(args.input, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        name = args.name or "run"
    else:
        ap.error("--input 또는 --from-eeyore 중 하나가 필요합니다")

    neg, pos = load_valence()
    utt = pd.DataFrame([{**r, **measure(r["text"], neg, pos)} for r in records])
    mean, ci, n = summarize(utt)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    utt.to_csv(OUT_DIR / f"{name}_utterances.csv", index=False)
    summary = mean.round(3).join(ci.round(3), rsuffix="_ci95").join(n)
    summary.to_csv(OUT_DIR / f"{name}_summary.csv")
    plot(mean, ci, n, OUT_DIR / f"{name}_bars.png")
    print(mean.round(2).join(n).T.to_string())
    print(f"\n→ {OUT_DIR / (name + '_bars.png')}")


if __name__ == "__main__":
    main()
