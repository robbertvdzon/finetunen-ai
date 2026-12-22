"""Meet de geselecteerde modelversie via Ollama of een lokale REST-server."""

import argparse
from functools import partial
import json
from math import exp
from pathlib import Path
import time
from urllib.request import Request, urlopen

from router import AFDELINGEN, VOORBEELD, berichten, lees, routeer, tel, verzoek

MARKERINGEN = (
    "<|object_ref_start|><|object_ref_end|><|box_start|><|box_end|>"
    "<|quad_start|><|quad_end|><|vision_start|><|vision_end|>"
)


def maak_verzoek(model, mail, route):
    if route == "lokaal":
        return {"onderwerp": mail.get("onderwerp", ""), "mail": mail["mail"]}
    payload = verzoek(model, mail)
    if route == "ollama":
        return payload
    prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in berichten(mail))
    payload.pop("messages")
    return payload | {"prompt": MARKERINGEN + prompt + "<|im_start|>assistant\n", "raw": True}


def voorspel(model, mail, route, poort=8000):
    if route == "ollama":
        return routeer(model, mail)
    url = (f"http://127.0.0.1:{poort}/routeer" if route == "lokaal"
           else "http://127.0.0.1:11434/api/generate")
    start = time.perf_counter()
    request = Request(url, json.dumps(maak_verzoek(model, mail, route)).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        resultaat = json.load(response)
    ms = round(1000 * (time.perf_counter() - start), 2)
    if route == "lokaal":
        return {"code": resultaat["code"], "score": resultaat["score"], "ms": ms}
    code = resultaat["response"].strip()
    tokens = resultaat.get("logprobs", [])
    if code in AFDELINGEN and not tokens:
        raise ValueError("Ollama heeft geen logprobs geretourneerd voor de gekozen letter.")
    score = exp(tokens[0]["logprob"]) if tokens and code in AFDELINGEN else 0
    return {"code": code, "score": score, "ms": ms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actie", choices=("verzoek", "meten"))
    parser.add_argument("model")
    parser.add_argument("--via", choices=("ollama", "zachte-prompt", "lokaal"), default="ollama")
    parser.add_argument("--validatie", type=Path, default=Path("validatie.jsonl"))
    parser.add_argument("--eindtest", type=Path, default=Path("eindtest.jsonl"))
    parser.add_argument("--poort", type=int, default=8000)
    parser.add_argument("--handmatig", action="store_true")
    args = parser.parse_args()
    if args.actie == "verzoek":
        print(json.dumps(maak_verzoek(args.model, VOORBEELD, args.via), ensure_ascii=False))
        return
    route = partial(voorspel, args.model, route=args.via, poort=args.poort)
    start = time.perf_counter()
    voorbeeld = route(VOORBEELD)
    valid = lees(args.validatie)
    voorstellen = [route(mail) for mail in valid]
    tel_routes = partial(tel, handmatig=args.handmatig)
    def sleutel(p):
        score = tel_routes(valid, voorstellen, p)
        telling = score["aantallen"]
        verkeerde_afdeling = telling.get("verkeerde_specialist", 0) + telling.get("verkeerde_klantenservice", 0)
        return score["foutpunten"], verkeerde_afdeling, p

    drempel = min(range(101), key=sleutel)
    test = lees(args.eindtest)
    uitkomsten = [route(mail) for mail in test]
    print(json.dumps({
        "model": args.model, "runtime": args.via, "voorbeeld": voorbeeld, "drempel": drempel,
        "validatie": {
            "zonder_drempel": tel_routes(valid, voorstellen),
            "met_drempel": tel_routes(valid, voorstellen, drempel),
        },
        "zonder_drempel": tel_routes(test, uitkomsten), "met_drempel": tel_routes(test, uitkomsten, drempel),
        "testduur_seconden": round(time.perf_counter() - start, 2),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
