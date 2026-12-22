"""Train een LoRA-mailrouter met Transformers en PEFT."""

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
    Trainer, TrainingArguments, set_seed,
)

MODEL = "DTAI-KULeuven/robbert-2023-dutch-base"
REVISIE = "1164b2df6d3ceb1735900c839da8de9bad1a99f9"
AFDELINGEN = (
    "klantenservice", "nieuwe_reparaties", "planning",
    "nazorg", "onderdelen", "facturatie",
)
ADAPTER = Path("adapter")


def tekst(onderwerp, mail):
    return f"Onderwerp: {onderwerp}\n\n{mail}"


def laad_model():
    return AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISIE, num_labels=len(AFDELINGEN),
        id2label=dict(enumerate(AFDELINGEN)),
    )


def train(tokenizer):
    def voorbeelden(naam):
        mails = (json.loads(regel) for regel in Path(f"{naam}.jsonl").read_text(encoding="utf-8").splitlines())
        return [
            {**tokenizer(tekst(m["onderwerp"], m["mail"]), truncation=True, max_length=256),
             "labels": AFDELINGEN.index(m["afdeling"])}
            for m in mails
        ]

    set_seed(42)
    model = get_peft_model(laad_model(), LoraConfig(
        task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,
        target_modules=["query", "value"], layers_to_transform=[11], layers_pattern="layer",
        modules_to_save=["classifier"],
    ))
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="checkpoints", learning_rate=0.0003, num_train_epochs=8,
            per_device_train_batch_size=8, per_device_eval_batch_size=16,
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
            load_best_model_at_end=True, metric_for_best_model="accuracy",
            optim="adamw_torch", dataloader_pin_memory=False, report_to="none",
        ),
        train_dataset=voorbeelden("train"),
        eval_dataset=voorbeelden("validatie"),
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda batch: {
            "accuracy": float((batch.predictions.argmax(axis=-1) == batch.label_ids).mean())
        },
    )
    trainer.train()
    model.save_pretrained(ADAPTER)
    uitkomst = trainer.predict(voorbeelden("eindtest"))
    juist = int((uitkomst.predictions.argmax(axis=-1) == uitkomst.label_ids).sum())
    print(f"Eindtest: {juist}/{len(uitkomst.label_ids)} juiste afdelingen")


def laad_router():
    if not (ADAPTER / "adapter_config.json").is_file():
        raise SystemExit("Draai eerst: python router.py train")
    apparaat = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISIE)
    model = PeftModel.from_pretrained(laad_model(), ADAPTER).to(apparaat).eval()
    return model, tokenizer


def routeer(model, tokenizer, onderwerp, mail):
    invoer = tokenizer(tekst(onderwerp, mail), truncation=True, max_length=256,
                       return_tensors="pt").to(model.device)
    with torch.inference_mode():
        scores = model(**invoer).logits
    return AFDELINGEN[int(scores.argmax(dim=-1).item())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actie", choices=("train", "routeer"))
    parser.add_argument("--onderwerp", default="")
    parser.add_argument("--mail")
    args = parser.parse_args()
    if args.actie == "routeer" and not args.mail:
        parser.error("Geef de mailtekst mee met --mail.")
    if args.actie == "train":
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISIE)
        train(tokenizer)
    else:
        model, tokenizer = laad_router()
        print(routeer(model, tokenizer, args.onderwerp, args.mail))
