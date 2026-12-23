if args.actie == "train":
    mails, valid = lees("train"), lees("validatie")
    mapje.mkdir()
    try:
        train(mails, valid)
    except Klaar:
        print("Geen verbetering in de laatste vijf controles.")
    print("Gekozen versie:", bestand)
else:
    herstel()
    if args.actie == "getrainde-mail":
        afdeling(voorspel(mails))
        raise SystemExit(0)
    if args.actie == "meet":
        valid = lees("validatie")
        goed = tel(valid, voorspel(valid))
        assert goed == int((mapje / "validatie.txt").read_text()), goed
        print(f"Validatie gekozen versie: {goed}/{len(valid)}")
    toon("Met training:", mails, voorspel(mails))
