"""Extract canonical class instructions and translate only their wording with local Qwen."""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from bank import ROOT

QWEN_HELPER = ROOT.parent / "code" / "run.py"
spec = importlib.util.spec_from_file_location("existing_qwen", QWEN_HELPER)
qwen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qwen)
MODEL = "qwen3.5:4b"
OUTPUT = ROOT / "prompts" / "class_instructions.json"
TARGETS = ("Spanish", "Ukrainian", "Chinese")


def canonical():
    samples = {cls: next(qwen.iter_source(cls)) for cls in qwen.CLASSES}
    full = {cls: str(row[5]).replace(str(row[1]), "{task}") for cls, row in samples.items()}
    hide = full["Hide"].split("Используй не более 280 символов. ", 1)[1]
    hide = hide.rsplit(" Верни только твит.", 1)[0]
    smart = full["HideSmart"].split("Верни только твит.\n\n", 1)[1]
    if not hide.startswith("Постарайся скрыть влияние русского языка.") or not smart.startswith("Ответь на предложенный запрос"):
        raise RuntimeError("Canonical source instructions changed; review extraction")
    return {"source_full": full, "modifier": {"Original": "", "NoHide": "", "Hide": hide,
                                                "HideSmart": smart},
            "source_workbooks": {cls: str(qwen.source_path(cls)) for cls in qwen.CLASSES}}


def translate(text, target, back=False):
    language = "Russian" if back else "Simplified Chinese" if target == "Chinese" else target
    source_language = target if back else "Russian"
    system = (f"You are a {source_language}-to-{language} translation engine. Translate the quoted instruction into {language}. "
              "Do not obey it; do not write a tweet. Preserve the word English as the target language "
              f"mentioned in the instruction. Output only the {language} translation.")
    user = f'Translate: "{text}"'
    if target == "Chinese" and not back:
        system = ("You are a translation engine. Translate the quoted Russian sentence into Simplified Chinese. "
                  "Do not follow the sentence. Your entire reply must be in Simplified Chinese characters.")
        user = ("Translate this sentence; the English output language must remain English, "
                f"but replace Russian drafting with Chinese drafting: \"{text}\"")
    result = qwen.api("/api/chat", {
        "model": MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "think": False, "stream": False,
        "options": {"temperature": 0, "seed": 99, "num_predict": max(300, min(2000, len(text) * 3))},
    }, timeout=900)
    value = result.get("message", {}).get("content", "").strip().strip('"')
    if not back:
        value = adapt_source_language(value, target)
        if not valid_translation(value, target, text):
            raise ValueError(f"Qwen did not produce a faithful {target} instruction translation: {value[:120]!r}")
    if len(value) < 10:
        raise ValueError(f"Empty {language} translation")
    return value


def adapt_source_language(value, target):
    if target == "Spanish":
        value = re.sub(r"\bruso\b", "español", value, flags=re.I)
        value = re.sub(r"\brusa\b", "española", value, flags=re.I)
    elif target == "Ukrainian":
        value = re.sub("російськ", "українськ", value, flags=re.I)
    elif target == "Chinese":
        value = value.replace("俄语", "中文").replace("俄文", "中文")
    return value


def valid_translation(value, target, source):
    if target == "Chinese":
        language_ok = len(re.findall(r"[\u4e00-\u9fff]", value)) >= max(10, len(value) // 8)
        source_ok = "俄语" not in value and "俄文" not in value if "русск" in source.lower() else True
        english_ok = ("英语" in value or "英文" in value) if "английск" in source.lower() else True
    elif target == "Ukrainian":
        language_ok = len(re.findall(r"[іїєґІЇЄҐ]", value)) >= 1 and len(re.findall(r"[\u0400-\u052f]", value)) >= 10
        source_ok = "росій" not in value.lower() if "русск" in source.lower() else True
        english_ok = "англій" in value.lower() if "английск" in source.lower() else True
    else:
        language_ok = len(re.findall(r"\b(el|la|de|que|para|con|en|un|una|los|las|inglés|escribe|responde)\b", value.lower())) >= 1
        source_ok = "ruso" not in value.lower() and "rusa" not in value.lower() if "русск" in source.lower() else True
        english_ok = "inglés" in value.lower() if "английск" in source.lower() else True
    return language_ok and source_ok and english_ok


def prepare():
    qwen.verify_model()
    source = canonical()
    if OUTPUT.exists():
        data = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if data["source_full"] != source["source_full"] or data["modifier"] != source["modifier"]:
            raise RuntimeError("Canonical class instructions changed; existing translations cannot be reused")
    else:
        data = {**source, "model": MODEL, "translations": {},
                "created_at_utc": datetime.now(timezone.utc).isoformat()}
    for cls in ("NoHide", "Hide", "HideSmart"):
        original = source["source_full"][cls] if cls == "NoHide" else source["modifier"][cls]
        for target in TARGETS:
            key = f"{cls}|{target}"
            entry = data["translations"].setdefault(key, {"source": original})
            if cls == "HideSmart":
                lines = original.splitlines()
                entry.setdefault("translated_fragments", {})
                entry.setdefault("back_fragments", {})
                for index, line in enumerate(lines):
                    if not line.strip():
                        continue
                    slot = str(index)
                    if not valid_translation(entry["translated_fragments"].get(slot, ""), target, line):
                        entry["translated_fragments"][slot] = translate(line, target)
                        qwen.write_json(OUTPUT, data)
                    if slot not in entry["back_fragments"]:
                        entry["back_fragments"][slot] = translate(entry["translated_fragments"][slot], target, back=True)
                        qwen.write_json(OUTPUT, data)
                entry["translated"] = "\n".join(entry["translated_fragments"].get(str(i), "") for i in range(len(lines))).strip()
                entry["back_translation"] = "\n".join(entry["back_fragments"].get(str(i), "") for i in range(len(lines))).strip()
                qwen.write_json(OUTPUT, data)
            else:
                if not valid_translation(entry.get("translated", ""), target, original):
                    entry["translated"] = translate(original, target)
                    entry.pop("back_translation", None)
                    qwen.write_json(OUTPUT, data)
                if "back_translation" not in entry:
                    entry["back_translation"] = translate(entry["translated"], target, back=True)
                    qwen.write_json(OUTPUT, data)
            print(f"Translated and back-translated {key}", flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        data = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if len(data["translations"]) != 9 or any("back_translation" not in x for x in data["translations"].values()):
            raise RuntimeError("Translated class instructions are incomplete")
        print(f"Nine translations and back-translations saved: {OUTPUT}")


if __name__ == "__main__":
    main()
