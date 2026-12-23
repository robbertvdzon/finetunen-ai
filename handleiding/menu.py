import subprocess
import sys

def menu():
    while True:
        print("\n" + keuzelijst)
        keuze = input("Jouw keuze: ").strip()
        if keuze == "0":
            return
        if keuze not in (("1",) if methode == "basis" else ("1", "2", "3", "4", "5")):
            print("Kies een nummer uit het menu.")
            continue

        # Elke keuze start met een schone Qwen. Na afloop komt het geheugen vrij.
        opdracht = [sys.executable, "-u", __file__]
        if keuze in ("2", "4"):
            opdracht.append("--kort")
        if keuze in ("2", "3"):
            subprocess.run(["caffeinate", "-i", *opdracht, "train"])
        else:
            mail = input("E-mail: ").strip()
            if mail:
                actie = "basis-mail" if keuze == "1" else "getrainde-mail"
                subprocess.run([*opdracht, actie], input=mail, text=True)
            else:
                print("Vul een mail in.")

if len(sys.argv) == 1:
    try:
        menu()
    except (EOFError, KeyboardInterrupt):
        print()
    raise SystemExit(0)
