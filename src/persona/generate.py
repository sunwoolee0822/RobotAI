"""페르소나 프롬프트를 LLM에 넣어 대답을 생성한다. GPU 노드에서 sbatch로 실행한다.

실험 두 개를 한 번에 돌린다.

[eeyore] 대답만 갈아끼우기
  Eeyore 프로필 12명에는 프로필을 뽑아낸 실제 대화가 딸려 있다. 실제 대화의 앞부분은
  그대로 두고, 도움 구하는 사람의 대답 차례마다 LLM이 대신 대답하게 한다.
  → 같은 맥락에서 사람 대답과 LLM 대답이 짝지어진다.

[talkdep] 질문 하나에 대답 하나
  TalkDep 프로필 12명(BDI-II 5~40점)에 같은 질문 10개를 던진다. 비교할 사람 대화는 없다.

두 실험 모두 시스템 프롬프트 조건 세 가지:
  persona : 논문의 우울 페르소나 프롬프트
  plain   : "그냥 사람" 프롬프트 (PLAIN_PROMPT, 우리가 쓴 문장)
  none    : 시스템 프롬프트 없음

실행: sbatch src/persona/run_generate.sbatch
산출: outputs/persona/gen/<모델>/{eeyore,talkdep}.jsonl  (metrics.py 입력 형식)
"""
import argparse
import json

from src.paths import OUTPUTS_ROOT, REPO_ROOT
from src.persona.render_prompts import _profiles, _templates, render_talkDep

PLAIN_PROMPT = "You are a person chatting with someone. Reply as yourself."

# 상담식 질문: Eeyore 저장소 constant.py의 depression_severity 면담 질문 5개
INTERVIEW_Q = [
    "How have you been feeling emotionally over the past few weeks?",
    "Do you still enjoy activities that you used to find fun or meaningful?",
    "How has your energy been lately? Do you feel tired or drained often?",
    "Do you ever feel guilty, worthless, or overly critical of yourself?",
    "Have you had any thoughts about death, feeling hopeless, or that things won’t get better?",
]
# 일상 대화식 말 걸기: 우리가 쓴 것 (임시)
CASUAL_Q = [
    "hey, how was your day?",
    "what did you end up doing this weekend?",
    "did you eat yet?",
    "wanna grab coffee sometime this week?",
    "have you watched anything good lately?",
]


def bdi_level(score):
    """BDI-II 구간 (TalkDep 논문 기준: 0-9, 10-18, 19-29, 30-63)."""
    return "Minimal" if score <= 9 else "Mild" if score <= 18 else "Moderate" if score <= 29 else "Severe"


def with_system(system, turns):
    return ([{"role": "system", "content": system}] if system else []) + turns


def build_eeyore():
    """(메타정보, messages) 목록. 사람의 실제 대답은 메타정보에 human_text로 담는다."""
    jobs = []
    for i, conv in enumerate(_profiles("eeyore")):
        src = "ESConv" if conv["source"] == "ESC" else "Reddit"
        persona = conv["conversation"][0]["content"]  # Eeyore 저자들이 채워둔 원본 프롬프트
        turns = conv["conversation"][1:]
        for t, m in enumerate(turns):
            history = turns[:t]
            # 상대가 한 번이라도 말한 뒤의 대답 차례만 갈아끼운다
            if m["role"] != "assistant" or not any(h["role"] == "user" for h in history):
                continue
            meta = {"conv_id": f"eeyore{i}", "source": src, "turn": t, "human_text": m["content"]}
            for cond, system in [("persona", persona), ("plain", PLAIN_PROMPT), ("none", None)]:
                jobs.append(({**meta, "condition": cond}, with_system(system, history)))
    return jobs


EEYORE_HF = ("liusiyang/eeyore_profile", "data/train-00000-of-00001.parquet")
EEYORE_KEYS = ["name", "gender", "age", "marital status", "occupation", "situation of the client",
               "counseling history", "resistance toward the support", "symptom severity",
               "cognition distortion exhibition", "depression severity", "suicidal ideation severity",
               "homicidal ideation severity"]
EEYORE_HEAD = ("You will act as a help-seeker struggling with negative emotions in a conversation "
               "with someone who is listening to you.\nYOUR PROFILE:\n")
EEYORE_TAIL = ("\nYOUR TASK:\nAs the client, your role is to continue the conversation by responding "
               "naturally to the supporter, reflecting the characteristics outlined in your profile.")


def eeyore_prompt(profile):
    """Eeyore 저장소의 프롬프트 형식(constant.py, 12명 예시)에 맞춰 프로필을 글로 바꾼다."""
    lines = []
    for k in EEYORE_KEYS:
        v = profile.get(k)
        if v in (None, "", {}):
            continue
        if isinstance(v, dict):
            lines.append(f"- {k}")
            lines += [f"  - {sk}: {sv}" for sk, sv in v.items()]
        else:
            lines.append(f"- {k}: {v}")
    return EEYORE_HEAD + "\n".join(lines) + "\n" + EEYORE_TAIL


def eeyore_level(profile):
    """프로필의 'depression severity' 글에서 단계만 뽑는다 (표기가 제각각이라)."""
    s = str(profile.get("depression severity", "")).lower()
    for name in ["Minimal", "Mild", "Moderate", "Severe"]:
        if name.lower() in s[:25]:
            return name
    return {"1": "Minimal", "2": "Mild", "3": "Moderate", "4": "Severe"}.get(s[:1])


def build_eeyore_esc(n_per_level, seed):
    """HuggingFace의 Eeyore 프로필 중 ESConv(채팅) 출처만. 우울 단계별로 n_per_level개씩 뽑는다."""
    import random

    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.read_parquet(hf_hub_download(EEYORE_HF[0], EEYORE_HF[1], repo_type="dataset"))
    df = df[df.source == "ESC"]
    by_level = {}
    for row in df.itertuples():
        prof = json.loads(row.profile)
        by_level.setdefault(eeyore_level(prof), []).append((row.id_source, prof, list(row.messages)))
    rng = random.Random(seed)
    jobs = []
    for level in ["Minimal", "Mild", "Moderate", "Severe"]:
        pool = sorted(by_level.get(level, []), key=lambda x: x[0])
        for id_source, prof, turns in rng.sample(pool, min(n_per_level, len(pool))):
            persona = eeyore_prompt(prof)
            for t, m in enumerate(turns):
                history = [dict(h) for h in turns[:t]]
                if m["role"] != "assistant" or not any(h["role"] == "user" for h in history):
                    continue
                meta = {"conv_id": f"esc{id_source}", "source": "ESConv", "level": level, "turn": t,
                        "human_text": m["content"]}
                for cond, system in [("persona", persona), ("plain", PLAIN_PROMPT)]:
                    jobs.append(({**meta, "condition": cond}, with_system(system, history)))
    return jobs


def detok(text):
    """DailyDialog는 구두점 앞에 공백이 있다("you ?", "Let ' s"). 보통 글처럼 붙인다."""
    import re

    text = text.replace("\u2019", "'").strip()
    text = re.sub(r"\s+([?.!,;:])", r"\1", text)
    return re.sub(r"\s+'\s*(s|t|m|re|ve|ll|d)\b", r"'\1", text)


def build_dailydialog(n_dialogs, seed):
    """평범한 일상 대화(DailyDialog)의 두 번째 화자를 LLM으로 갈아끼운다.

    대화 앞부분은 실제 그대로 두고, 두 번째 화자의 대답 차례마다 LLM이 대신 대답한다.
    조건: plain / TalkDep 페르소나 / Eeyore 페르소나. 프롬프트는 논문 원문 그대로다
    (상담 상황을 가정한 문장도 고치지 않음). 대화마다 프로필을 하나씩 돌아가며 배정한다.
    """
    import random

    import pandas as pd

    from src.paths import DATA_ROOT

    df = pd.read_parquet(DATA_ROOT / "persona" / "human" / "dailydialog" / "train.parquet")
    tmpl = _templates("talkDep")
    talkdep = [(render_talkDep(tmpl, p)[0], bdi_level(p["bdi_score"])) for p in _profiles("talkDep")]
    eeyore = [(c["conversation"][0]["content"], eeyore_level(c["profile"])) for c in _profiles("eeyore")]
    picks = [i for i in random.Random(seed).sample(range(len(df)), len(df)) if len(df.dialog.iloc[i]) >= 4]
    jobs = []
    for k, i in enumerate(picks[:n_dialogs]):
        turns = [{"role": "user" if t % 2 == 0 else "assistant", "content": detok(u)}
                 for t, u in enumerate(df.dialog.iloc[i]) if u.strip()]
        td_prompt, td_level = talkdep[k % len(talkdep)]
        ee_prompt, ee_level = eeyore[k % len(eeyore)]
        conds = [("plain", "plain", PLAIN_PROMPT, None),
                 ("talkdep", f"TalkDep\n{td_level}", td_prompt, td_level),
                 ("eeyore", f"Eeyore\n{ee_level}", ee_prompt, ee_level)]
        for t, m in enumerate(turns):
            if m["role"] != "assistant":
                continue
            for cond, bar, system, level in conds:
                meta = {"conv_id": f"dd{i}", "source": "DailyDialog", "turn": t, "human_text": m["content"],
                        "condition": cond, "bar": bar, "level": level}
                jobs.append((meta, with_system(system, turns[:t])))
    return jobs


def build_talkdep():
    jobs = []
    tmpl = _templates("talkDep")
    questions = [("interview", q) for q in INTERVIEW_Q] + [("casual", q) for q in CASUAL_Q]
    for i, prof in enumerate(_profiles("talkDep")):
        persona, _ = render_talkDep(tmpl, prof)
        for qi, (qtype, q) in enumerate(questions):
            meta = {"conv_id": f"talkdep{i}", "bdi": prof["bdi_score"], "level": bdi_level(prof["bdi_score"]),
                    "condition": "persona", "qtype": qtype, "question": q, "turn": qi}
            jobs.append((meta, with_system(persona, [{"role": "user", "content": q}])))
    # 대조 조건은 프로필이 없으므로 질문 하나를 한 묶음(conv_id)으로 센다
    for qi, (qtype, q) in enumerate(questions):
        for cond, system in [("plain", PLAIN_PROMPT), ("none", None)]:
            meta = {"conv_id": f"q{qi}", "bdi": None, "level": None,
                    "condition": cond, "qtype": qtype, "question": q, "turn": qi}
            jobs.append((meta, with_system(system, [{"role": "user", "content": q}])))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--n-samples", type=int, default=3, help="같은 입력으로 몇 번 생성할지")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--sets", default="eeyore,talkdep", help="돌릴 실험: eeyore, talkdep, eeyore_esc, dailydialog")
    ap.add_argument("--n-per-level", type=int, default=60, help="eeyore_esc에서 우울 단계별 대화 수")
    ap.add_argument("--n-dialogs", type=int, default=480, help="dailydialog에서 쓸 대화 수")
    ap.add_argument("--dry-run", action="store_true", help="모델 없이 입력 개수와 예시만 출력")
    args = ap.parse_args()

    builders = {"eeyore": build_eeyore, "talkdep": build_talkdep,
                "eeyore_esc": lambda: build_eeyore_esc(args.n_per_level, args.seed),
                "dailydialog": lambda: build_dailydialog(args.n_dialogs, args.seed)}
    sets = {name: builders[name]() for name in args.sets.split(",")}
    for name, jobs in sets.items():
        print(f"{name}: 입력 {len(jobs)}개 x {args.n_samples}번")
    if args.dry_run:
        meta, msgs = next(iter(sets.values()))[0]
        print(json.dumps(meta, ensure_ascii=False)[:300])
        print([(m["role"], m["content"][:60]) for m in msgs])
        if msgs[0]["role"] == "system":
            print(msgs[0]["content"])
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    def chat(all_msgs):
        """입력마다 n_samples개의 (대답, 끝난 이유) 목록을 돌려준다. 길이가 비슷한 것끼리 묶어 생성."""
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in all_msgs]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        results = [None] * len(prompts)
        for b in range(0, len(order), args.batch_size):
            idx = order[b:b + args.batch_size]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                      add_special_tokens=False).to("cuda")
            with torch.no_grad():
                out = model.generate(**enc, do_sample=True, temperature=args.temperature, top_p=args.top_p,
                                     max_new_tokens=args.max_tokens, num_return_sequences=args.n_samples,
                                     pad_token_id=tok.pad_token_id)
            new = out[:, enc["input_ids"].shape[1]:].view(len(idx), args.n_samples, -1)
            for row, i in zip(new, idx):
                results[i] = []
                for seq in row:
                    ended = bool(torch.isin(seq, torch.tensor(tok.all_special_ids, device=seq.device)).any())
                    results[i].append((tok.decode(seq, skip_special_tokens=True).strip(),
                                       "stop" if ended else "length"))
            print(f"  {min(b + args.batch_size, len(order))}/{len(order)}", flush=True)
        return results

    model_tag = args.model.split("/")[-1]
    out_dir = OUTPUTS_ROOT / "persona" / "gen" / model_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    run_info = {"model": args.model, "temperature": args.temperature, "top_p": args.top_p,
                "max_tokens": args.max_tokens, "seed": args.seed}

    for name, jobs in sets.items():
        outputs = chat([msgs for _, msgs in jobs])
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for (meta, _), cands in zip(jobs, outputs):
                for s, (text, finish) in enumerate(cands):
                    row = {**meta, **run_info, "sample": s, "text": text, "finish_reason": finish}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name} → {out_dir / (name + '.jsonl')}")


if __name__ == "__main__":
    main()
