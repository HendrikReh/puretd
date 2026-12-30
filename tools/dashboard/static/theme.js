// Apply a saved theme before first paint. Without one, the page follows macOS.
try {
  const saved = localStorage.getItem("puretd-theme");
  if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;
} catch {}
