if sys.argv[1] == "train":
    mails, valid = lees("train"), lees("validatie")
    assert len(mails) == 20000 and len(valid) == 1000
    mapje.mkdir()  # Stop als er al een training in deze map staat.
    try:
        train(mails, valid)
    except Klaar:
        print("Geen verbetering in de laatste vijf controles.")
    print("Gekozen versie:", bestand)
elif sys.argv[1] == "meet":
    herstel()
    goed = tel(lees("validatie"), voorspel(lees("validatie")))
    assert goed == int((mapje / "validatie.txt").read_text()), goed
    test = lees("eindtest")
    print("Eindtest:", tel(test, voorspel(test)), "goed van", len(test))
elif sys.argv[1] == "zonder":
    origineel, _ = load("qwen")
    origineel.eval()
    test = lees("eindtest")
    print("Zonder training:", tel(test, basis(origineel, test)), "goed van", len(test))
