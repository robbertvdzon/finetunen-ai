def kenmerken(mails):
    uit = np.empty((len(mails), 1792), dtype=np.float32)
    klaar = 0
    for ix, tokens, n in batches(mails, 16):
        h = q.model(tokens).astype(mx.float32)
        geldig = mx.arange(tokens.shape[1])[None, :] < n[:, None]
        gem = (h * geldig[..., None]).sum(axis=1) / n[:, None]
        laatste = h[mx.arange(len(ix)), n - 1]
        uit[ix] = np.array(mx.concatenate([gem, laatste], axis=1))
        klaar += len(ix)
        if len(mails) > 1 and (klaar == len(mails) or klaar % (100 if kort else 1000) < len(ix)):
            print("Kenmerken berekend", klaar, "/", len(mails))
    return mx.array(uit)

class Kop(nn.Module):
    def __init__(self):
        super().__init__()
        self.laag = nn.Linear(1792, 7)
        self.gemiddelde = mx.zeros((1792,))
        self.spreiding = mx.ones((1792,))
        self.freeze(keys=["gemiddelde", "spreiding"], recurse=False)

    def __call__(self, x):
        return self.laag((x - self.gemiddelde) / self.spreiding)

def kies(x):
    return mx.argmax(mx.softmax(kop(x), axis=-1), axis=1).tolist()

def voorspel(mails):
    return kies(kenmerken(mails))

def herstel():
    global kop
    kop = Kop()
    for pad in (bestand, mapje / "normalisatie.safetensors"):
        kop.load_weights(str(pad), strict=False)
    kop.eval()

def train(mails, valid):
    global kop
    print("Qwen berekent eerst de kenmerken van de trainings- en validatiemails.")
    x, v = kenmerken(mails), kenmerken(valid)
    y = mx.array([namen.index(r["afdeling"]) for r in mails])
    kop = Kop()
    kop.gemiddelde = x.mean(axis=0)
    kop.spreiding = mx.maximum(x.std(axis=0), 0.01)
    mx.save_safetensors(str(mapje / "normalisatie.safetensors"),
                        dict(gemiddelde=kop.gemiddelde, spreiding=kop.spreiding))
    opt = optim.Adam(1e-3)
    selectie = Selectie(kop, lambda: tel(valid, kies(v)), len(valid))
    selectie.controle(0)

    def verlies(model, invoer, labels):
        return nn.losses.cross_entropy(model(invoer), labels, reduction="mean")

    leer = nn.value_and_grad(kop, verlies)
    rng = np.random.default_rng(42)
    stappen_per_ronde = len(mails) // 8
    maximum = stappen_per_ronde if kort else 50000
    interval = 10 if kort else 100
    for stap in range(1, maximum + 1):
        begin = (stap - 1) % stappen_per_ronde * 8
        if begin == 0:
            volgorde = rng.permutation(len(mails))
        i = mx.array(volgorde[begin:begin + 8])
        loss, grad = leer(kop, x[i], y[i])
        opt.update(kop, grad)
        mx.eval(kop.state, opt.state, loss)
        if stap % interval == 0 or stap == maximum:
            selectie.controle(stap)
