let currentUserId = "";
let currentConversationId = null;

document.addEventListener("DOMContentLoaded", function () {
  const msgInput = document.getElementById("msgInput");
  const sendBtn = document.getElementById("sendBtn");

  msgInput.addEventListener("input", function () {
    sendBtn.disabled = this.value.trim() === "";
  });

  msgInput.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
});

async function loadConversations() {
  currentUserId = document.getElementById("userId").value.trim();
  if (!currentUserId) {
    alert("Enter user_id");
    return;
  }

  const res = await fetch(
    `/api/v1/conversations/${encodeURIComponent(currentUserId)}`
  );
  if (!res.ok) throw new Error(await res.text());
  const data = await res.json();

  const list = document.getElementById("convList");
  list.innerHTML = "";

  (data.conversations || []).forEach((conv) => {
    const div = document.createElement("div");
    div.className =
      "conv" + (conv.conversation_id === currentConversationId ? " active" : "");
    div.dataset.conversationId = conv.conversation_id;

    div.innerHTML = `
      <strong>${escapeHtml(conv.title || "New Chat")}</strong>
      <br><small>${escapeHtml(conv.updated_at || conv.created_at || "")}</small>
    `;

    div.onclick = async () => {
      currentConversationId = conv.conversation_id;
      highlightConversations();
      await loadMessages();
    };

    list.appendChild(div);
  });

  highlightConversations();
}

function highlightConversations() {
  document.querySelectorAll("#convList .conv").forEach((div) => {
    div.classList.toggle(
      "active",
      div.dataset.conversationId === currentConversationId
    );
  });
}

async function newConversation() {
  if (!currentUserId) {
    currentUserId = document.getElementById("userId").value.trim();
    if (!currentUserId) {
      alert("Enter user_id");
      return;
    }
  }

  const res = await fetch("/api/v1/start_conversation", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_id: currentUserId }),
  });

  if (!res.ok) throw new Error(await res.text());
  const data = await res.json();

  currentConversationId = data.conversation_id;
  await loadConversations();
  await loadMessages();
}

async function loadMessages() {
  if (!currentConversationId || !currentUserId) return;

  const res = await fetch(
    `/api/v1/messages/${currentConversationId}?user_id=${encodeURIComponent(
      currentUserId
    )}`
  );
  if (!res.ok) throw new Error(await res.text());
  const data = await res.json();

  const box = document.getElementById("messages");
  box.innerHTML = "";

  (data.messages || []).forEach((m) => {
    appendMessage(m.role, m.content);
  });

  box.scrollTop = box.scrollHeight;
}

function appendMessage(role, content) {
  const box = document.getElementById("messages");
  const div = document.createElement("div");
  div.className = `message ${role === "user" ? "msg-user" : "msg-bot"}`;

  const span = document.createElement("span");
  span.className = "msg-bubble";

  // User uses textContent, assistant can show line breaks
  if (role === "assistant") {
    span.innerHTML = escapeHtml(content || "").replace(/\n/g, "<br>");
  } else {
    span.textContent = content || "";
  }

  div.appendChild(span);
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

function appendTyping() {
  const box = document.getElementById("messages");
  const typingDiv = document.createElement("div");
  typingDiv.className = "message msg-bot";
  typingDiv.dataset.typing = "1";
  typingDiv.innerHTML =
    '<div class="msg-bubble"><div class="typing-dots"><span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span></div></div>';
  box.appendChild(typingDiv);
  box.scrollTop = box.scrollHeight;
  return typingDiv;
}

function removeTyping(typingDiv) {
  if (typingDiv && typingDiv.parentNode) {
    typingDiv.parentNode.removeChild(typingDiv);
  }
}

async function sendMessage() {
  const msgInput = document.getElementById("msgInput");
  const sendBtn = document.getElementById("sendBtn");
  const msg = msgInput.value.trim();
  if (!msg) return;

  if (!currentUserId) {
    currentUserId = document.getElementById("userId").value.trim();
    if (!currentUserId) {
      alert("Set user_id first");
      return;
    }
  }

  sendBtn.disabled = true;
  msgInput.disabled = true;

  const payload = {
    user_id: currentUserId,
    conversation_id: currentConversationId,
    message: msg,
  };

  // Show user immediately
  appendMessage("user", msg);
  msgInput.value = "";

  // Show typing
  const typingDiv = appendTyping();

  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 45000); // 45s timeout

    const res = await fetch("/api/v1/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    clearTimeout(timeout);

    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();

    removeTyping(typingDiv);

    const answer = (data.answer || "").trim();
    appendMessage(
      "assistant",
      answer.length ? answer : "Sorry, I'm having trouble answering right now."
    );

    currentConversationId = data.conversation_id;

    // Refresh sidebar (titles update)
    await loadConversations();
  } catch (error) {
    console.error("Send message error:", error);
    removeTyping(typingDiv);

    // Show a visible assistant error message (so UI never looks blank)
    appendMessage(
      "assistant",
      "Sorry, something went wrong. Please try again."
    );
  } finally {
    msgInput.disabled = false;
    msgInput.focus();
    sendBtn.disabled = msgInput.value.trim() === "";
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}