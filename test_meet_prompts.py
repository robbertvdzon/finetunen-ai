from meet_prompts import instructie, beoordeel, INSTRUCTIES, router


def test_instructies():
    assert len({instructie(k)[0] for k in INSTRUCTIES}) == 6
    assert instructie("huidig")[0]==router.PROMPT.strip()
    for k in INSTRUCTIES:
        assert set(instructie(k)[1].values())==set("ABCDEF")
    assert instructie("letters")[1]["D"]=="C"


def test_drempel():
    mails=[dict(id="1",afdeling="planning"),dict(id="2",afdeling="handmatig_uitzoeken")]
    r=beoordeel(mails,[dict(ms=2,code="C",score=.9),dict(ms=2,code="F",score=.2)])
    assert r["met_drempel"]["goed"]==2 and r["drempel"]==21


if __name__=="__main__":
    test_instructies()
    test_drempel()


def test_json():
    from meet_vormen import lees_antwoord
    tokens=['{"afdeling":"','Plan','ning','"}']
    logs=[dict(token=t,logprob=-0.5) for t in tokens]
    code,score=lees_antwoord(''.join(tokens),logs,'json')
    assert code=='C' and round(score,3)==0.368
    assert lees_antwoord('geen json', [], 'json')==('',0)


if __name__=="__main__":
    test_json()
