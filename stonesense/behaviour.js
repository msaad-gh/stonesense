// Things Gradio has no setting for: dropping a file on the black area, the seconds counter,
// and noticing that the application was closed. Everything else is plain Gradio.
(() => {
  const $ = (selector) => document.querySelector(selector);
  const chooseButton = () => $('#ss-choose');
  const locked = () => !chooseButton() || chooseButton().disabled;
  const overFilm = (event) => event.target instanceof Element && event.target.closest('#ss-viewer');
  const hasFiles = (event) => [...(event.dataTransfer?.types ?? [])].includes('Files');

  document.addEventListener('click', (event) => {
    if (event.target instanceof Element && event.target.closest('.ss-empty') && !locked()) chooseButton().click();
  });

  // A file dropped beside the black area must not make the browser leave the app.
  window.addEventListener('dragover', (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    const accept = Boolean(overFilm(event)) && !locked();
    event.dataTransfer.dropEffect = accept ? 'copy' : 'none';
    document.documentElement.classList.toggle('ss-dragging', accept);
  });
  window.addEventListener('dragleave', (event) => {
    if (!event.relatedTarget) document.documentElement.classList.remove('ss-dragging');
  });
  window.addEventListener('drop', (event) => {
    document.documentElement.classList.remove('ss-dragging');
    if (!hasFiles(event)) return;
    event.preventDefault();
    if (!overFilm(event) || locked()) return;
    // Hand the file to the Choose image button, so there is a single way in.
    const input = $('#ss-toolbar input[type=file]');
    input.files = event.dataTransfer.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
  });

  setInterval(() => {
    document.body?.classList.remove('dark'); // the design has one, light, colour scheme
    const input = $('#ss-toolbar input[type=file]');
    if (input && !input.accept) input.accept = '.jpg,.jpeg,.png,image/jpeg,image/png';
    document.querySelectorAll('[data-seconds]').forEach((el) => {
      el.startedAt ??= performance.now();
      el.textContent = `${Math.floor((performance.now() - el.startedAt) / 1000)} s`;
    });
    document.querySelectorAll('time[datetime]:not([data-local])').forEach((el) => {
      el.dataset.local = '';
      el.textContent = new Date(el.dateTime).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
    });
  }, 250);

  setInterval(async () => {
    const label = $('[data-service]');
    if (!label) return;
    const alive = await fetch('./', { method: 'HEAD', cache: 'no-store' }).then(() => true, () => false);
    label.textContent = alive ? label.dataset.service : 'not responding';
  }, 5000);
})();
