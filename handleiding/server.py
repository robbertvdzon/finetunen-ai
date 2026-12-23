from http.server import BaseHTTPRequestHandler, HTTPServer

herstel()
standaard, _ = load("qwen")
standaard.eval()

class Mail(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path not in ("/zonder", "/met"):
            return self.send_error(404)
        try:
            n = int(self.headers["Content-Length"])
            if not 0 < n <= 8192:
                return self.send_error(413)
            r = json.loads(self.rfile.read(n))
            if len(encode(tekst(r))) > 509:
                return self.send_error(413)
        except (ValueError, KeyError, TypeError):
            return self.send_error(400)
        if self.path == "/zonder":
            keuze = basis(standaard, [r])[0]
        else:
            keuze = voorspel([r])[0]
        data = json.dumps({"afdeling": namen[keuze]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

print("Klaar op http://127.0.0.1:8765")
HTTPServer(("127.0.0.1", 8765), Mail).serve_forever()
