for (const blok of document.querySelectorAll('.terminal')) {
  const knop = document.createElement('button');
  knop.type = 'button';
  knop.textContent = 'Kopieer blok';
  knop.addEventListener('click', async () => {
    const code = blok.querySelector('code');
    try {
      await navigator.clipboard.writeText(code.textContent);
      knop.textContent = 'Gekopieerd';
    } catch {
      window.getSelection().selectAllChildren(code);
      knop.textContent = 'Geselecteerd · kopieer met ⌘C';
    }
    setTimeout(() => { knop.textContent = 'Kopieer blok'; }, 2200);
  });
  blok.prepend(knop);
}
