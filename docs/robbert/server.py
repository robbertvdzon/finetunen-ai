from fastapi import FastAPI
from pydantic import BaseModel, Field

from router import laad_router, routeer

model, tokenizer = laad_router()
app = FastAPI()


class Mail(BaseModel):
    onderwerp: str = ""
    mail: str = Field(min_length=1)


@app.post("/routeer")
def voorspel(bericht: Mail):
    afdeling = routeer(model, tokenizer, bericht.onderwerp, bericht.mail)
    return {"afdeling": afdeling}
