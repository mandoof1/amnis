// Runs before the first paint, so that a chosen theme does not flash the other one.
try {
  const theme = localStorage.getItem('amnis.theme');
  if (theme) document.documentElement.dataset.theme = theme;
} catch { /* storage is off: follow the system */ }
