from mlx_lm.tuner.callbacks import TrainingCallback

class Klaar(Exception):
    pass

class Selectie(TrainingCallback):
    def __init__(self, model, meet, aantal):
        self.model, self.meet = model, meet
        self.aantal = aantal
        self.record, self.stap = -1, 0

    def controle(self, stap):
        self.model.eval()
        goed = self.meet()
        print(f"Stap {stap} · validatie {goed}/{self.aantal}")
        if goed > self.record:
            self.record, self.stap = goed, stap
            waarden = dict(tree_flatten(self.model.trainable_parameters()))
            mx.save_safetensors(str(bestand), waarden)
            (mapje / "validatie.txt").write_text(str(goed))
        self.model.train()
        if stap >= 2500 and stap - self.stap >= 500:
            raise Klaar

    def on_train_loss_report(self, info):
        self.controle(info["iteration"])
