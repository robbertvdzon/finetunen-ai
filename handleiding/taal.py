from mlx_lm.tuner.trainer import train as leer, TrainingArgs

def voorspel(mails):
    return basis(q, mails)

def herstel():
    q.load_weights(str(bestand), strict=False)
    q.eval()

def train(mails, valid):
    data = []
    for r in mails:
        x = encode(tekst(r))
        antwoord = opties[namen.index(r["afdeling"])]
        assert len(x) <= 509
        data.append((x + antwoord + [tok.eos_token_id], len(x)))
    selectie = Selectie(q, lambda: tel(valid, voorspel(valid)), len(valid))
    selectie.controle(0)
    args = TrainingArgs(batch_size=8, iters=50 if kort else 50000,
                        steps_per_report=10 if kort else 100,
                        steps_per_save=50001, max_seq_length=512,
                        grad_checkpoint=methode == "volledig",
                        adapter_file=mapje / "laatste.safetensors")
    leer(model=q, optimizer=optim.Adam(leertempo), train_dataset=data,
         args=args, training_callback=selectie)
