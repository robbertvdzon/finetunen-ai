"""Open de getrainde variant als lokale REST-service met Python en MLX."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path

from router import AFDELINGEN
from vergelijk import classificeer, encodeer, geladen, kenmerken, uitkomsten


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methode")
    parser.add_argument("--model", default="./basis")
    parser.add_argument("--basisgewichten", type=Path)
    parser.add_argument("--uitvoer", type=Path, required=True)
    parser.add_argument("--poort", type=int, default=8000)
    parser.add_argument("--poortbestand", type=Path)
    args = parser.parse_args()
    model, tokenizer, _, beste, kop = geladen(args)

    class Routeer(BaseHTTPRequestHandler):
        def do_GET(self):
            self.antwoord(200 if self.path == "/gezond" else 404, {"methode": args.methode})

        def do_POST(self):
            if self.path != "/routeer":
                self.antwoord(404, {"fout": "Gebruik POST /routeer"})
                return
            try:
                lengte = int(self.headers.get("Content-Length", "0"))
                if not 0 < lengte <= 100_000:
                    raise ValueError("Verwacht een lokaal JSON-verzoek met onderwerp en mail.")
                bericht = json.loads(self.rfile.read(lengte))
                if not isinstance(bericht, dict) or not isinstance(bericht.get("mail"), str):
                    raise ValueError("Het veld mail moet tekst bevatten.")
                onderwerp = bericht.get("onderwerp", "")
                if not isinstance(onderwerp, str):
                    raise ValueError("Het veld onderwerp moet tekst bevatten.")
                tokens = encodeer(tokenizer, [{"onderwerp": onderwerp, "mail": bericht["mail"]}])
            except (ValueError, UnicodeError) as fout:
                self.antwoord(400, {"fout": str(fout)})
                return
            uit = (uitkomsten(model, tokenizer, tokens) if kop is None
                   else classificeer(kop, kenmerken(model, tokens)))[0]
            afdeling = AFDELINGEN.get(uit["code"], "klantenservice")
            self.antwoord(200, {"code": uit["code"], "score": uit["score"],
                                "afdeling": afdeling, "validatiedrempel": beste["drempel"]})

        def antwoord(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", args.poort), Routeer) as server:
        if args.poortbestand is not None:
            args.poortbestand.write_text(str(server.server_port), encoding="utf-8")
        server.serve_forever()


if __name__ == "__main__":
    main()
