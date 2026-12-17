(() => {
  const terminal = document.querySelector(".front .terminal");
  const button = terminal.querySelector("button");
  if (navigator.clipboard) {
    button.hidden = false;
    let reset;
    button.addEventListener("click", async () => {
      const commands = terminal.querySelector("pre code");
      try {
        await navigator.clipboard.writeText(commands.textContent);
        button.textContent = "Copied!";
      } catch {
        window.getSelection().selectAllChildren(commands);
        button.textContent = "Press ⌘C to copy";
      }
      clearTimeout(reset);
      reset = setTimeout(() => { button.textContent = "Copy commands"; }, 3000);
    });
  }
})();
