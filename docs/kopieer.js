for (const blok of document.querySelectorAll('.terminal, .kopieer-mail')) {
  const knop = document.createElement('button');
  knop.type = 'button';
  const label = blok.classList.contains('kopieer-mail') ? 'Kopieer mail' : 'Kopieer blok';
  knop.textContent = label;
  knop.addEventListener('click', async () => {
    const code = blok.querySelector('code, blockquote');
    try {
      await navigator.clipboard.writeText(code.textContent);
      knop.textContent = 'Gekopieerd';
    } catch {
      window.getSelection().selectAllChildren(code);
      knop.textContent = 'Geselecteerd · kopieer met ⌘C';
    }
    setTimeout(() => { knop.textContent = label; }, 2200);
  });
  if (blok.classList.contains('kopieer-mail')) blok.append(knop);
  else blok.prepend(knop);
}
