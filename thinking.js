document.addEventListener("DOMContentLoaded", function () {
  const chatLog = document.getElementById("chatLog");
  if (chatLog) {
    // Scroll to the latest message on load
    requestAnimationFrame(() => { chatLog.scrollTop = chatLog.scrollHeight; });
  }

  const form = document.getElementById("chat-form");
  const button = document.getElementById("send-button");
  const indicator = document.getElementById("thinking-indicator");

  if (!form) return;

  form.addEventListener("submit", function () {
    if (chatLog) { chatLog.scrollTop = chatLog.scrollHeight; }

    if (indicator) {
      indicator.style.display = "flex";
      indicator.style.alignItems = "center";
      indicator.style.gap = "8px";
    }
    if (button) {
      button.disabled = true;
      button.textContent = "Sending…";
    }
  });
});
