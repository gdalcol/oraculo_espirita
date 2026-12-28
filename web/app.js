(() => {
  "use strict";

  const STORAGE_KEY_HIST = "oraculo_espirita_historico_v1";
  const STORAGE_KEY_THEME = "oraculo_espirita_tema_v1";

  const DESCRICOES_ESTILO = {
    estudo: "Síntese direta, fundamentação cruzando obras, aplicação prática e referências.",
    direto: "Resposta concisa e objetiva com citações inline às fontes recuperadas.",
    pastoral: "Linguagem acolhedora e consoladora ancorada no Evangelho e na Codificação.",
  };

  const state = {
    estilo: "estudo",
    categoriasTodas: [],
    categoriasSelecionadas: new Set(),
    autor: "",
    topK: 8,
    apenasBusca: false,
    carregando: false,
    mensagens: [], // { id, role, content, citacoes?, modelo_usado?, latencia?, cache_hit?, apenas_busca?, estilo? }
    citacoesAtivas: [],
    msgAtivaId: null,
  };

  // --- Elementos DOM ---
  const elWorkspace = document.getElementById("workspace");
  const elStatusBase = document.getElementById("status-base");
  const elCategoriesList = document.getElementById("categorias-list");
  const elInputAutor = document.getElementById("input-autor");
  const elAutoresDatalist = document.getElementById("autores-datalist");
  const elInputTopK = document.getElementById("input-topk");
  const elTopKValor = document.getElementById("topk-valor");
  const elChkSomenteBusca = document.getElementById("chk-somente-busca");
  const elStatsBox = document.getElementById("stats-box");
  const elEstiloDesc = document.getElementById("estilo-desc");
  const elEmptyState = document.getElementById("empty-state");
  const elMessages = document.getElementById("messages");
  const elChatScroll = document.getElementById("chat-scroll");
  const elChatForm = document.getElementById("chat-form");
  const elInputPergunta = document.getElementById("input-pergunta");
  const elCharCount = document.getElementById("char-count");
  const elBtnEnviar = document.getElementById("btn-enviar");
  const elFilterSummary = document.getElementById("active-filters-summary");
  const elSourcesList = document.getElementById("sources-list");
  const elSourcesSubtitle = document.getElementById("sources-subtitle");
  const elSourcesCountTop = document.getElementById("sources-count-top");
  const elBtnTheme = document.getElementById("btn-theme");

  // --- Utilitários seguros ---
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatNumber(n) {
    return Number(n || 0).toLocaleString("pt-BR");
  }

  function renderInlineMarkdown(escapedLine, msgId) {
    // Negrito **texto**, itálico *texto*, código `texto` e citações [1]
    let html = escapedLine
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*([^*]+?)\*(?!\*)/g, "$1<em>$2</em>")
      .replace(/`([^`]+?)`/g, "<code>$1</code>");

    html = html.replace(/\[(\d{1,2})\]/g, (_, num) => {
      return `<button type="button" class="cite-pill" data-msg-id="${msgId}" data-cite="${num}" title="Ver fonte [${num}]">[${num}]</button>`;
    });
    return html;
  }

  function renderMarkdown(mdText, msgId) {
    const linhas = String(mdText || "").replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let inUl = false;
    let inOl = false;

    const fecharListas = () => {
      if (inUl) {
        out.push("</ul>");
        inUl = false;
      }
      if (inOl) {
        out.push("</ol>");
        inOl = false;
      }
    };

    for (const raw of linhas) {
      const linha = raw.trim();
      if (!linha) {
        fecharListas();
        continue;
      }

      if (/^---+$/.test(linha)) {
        fecharListas();
        out.push("<hr />");
        continue;
      }

      const mHead = linha.match(/^(#{1,4})\s+(.+)$/);
      if (mHead) {
        fecharListas();
        const nivel = mHead[1].length;
        out.push(`<h${nivel}>${renderInlineMarkdown(escapeHtml(mHead[2]), msgId)}</h${nivel}>`);
        continue;
      }

      if (linha.startsWith("> ")) {
        fecharListas();
        out.push(`<blockquote>${renderInlineMarkdown(escapeHtml(linha.slice(2)), msgId)}</blockquote>`);
        continue;
      }

      const mUl = linha.match(/^[-*•]\s+(.+)$/);
      if (mUl) {
        if (inOl) {
          out.push("</ol>");
          inOl = false;
        }
        if (!inUl) {
          out.push("<ul>");
          inUl = true;
        }
        out.push(`<li>${renderInlineMarkdown(escapeHtml(mUl[1]), msgId)}</li>`);
        continue;
      }

      const mOl = linha.match(/^\d+[.)]\s+(.+)$/);
      if (mOl) {
        if (inUl) {
          out.push("</ul>");
          inUl = false;
        }
        if (!inOl) {
          out.push("<ol>");
          inOl = true;
        }
        out.push(`<li>${renderInlineMarkdown(escapeHtml(mOl[1]), msgId)}</li>`);
        continue;
      }

      fecharListas();
      out.push(`<p>${renderInlineMarkdown(escapeHtml(linha), msgId)}</p>`);
    }

    fecharListas();
    return out.join("\n");
  }

  // --- Tema ---
  function aplicarTema(tema) {
    document.documentElement.setAttribute("data-theme", tema);
    elBtnTheme.textContent = tema === "dark" ? "Tema claro" : "Tema escuro";
    try {
      localStorage.setItem(STORAGE_KEY_THEME, tema);
    } catch (_) {}
  }

  function inicializarTema() {
    let tema = "light";
    try {
      const salvo = localStorage.getItem(STORAGE_KEY_THEME);
      if (salvo === "dark" || salvo === "light") tema = salvo;
    } catch (_) {}
    aplicarTema(tema);
  }

  // --- Persistência localStorage ---
  function salvarHistorico() {
    try {
      const compacto = state.mensagens.slice(-30);
      localStorage.setItem(STORAGE_KEY_HIST, JSON.stringify(compacto));
    } catch (_) {}
  }

  function carregarHistorico() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY_HIST);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        state.mensagens = parsed;
      }
    } catch (_) {}
  }

  // --- Resumo de filtros ativos ---
  function atualizarResumoFiltros() {
    const partes = [];
    if (
      state.categoriasSelecionadas.size > 0 &&
      state.categoriasSelecionadas.size < state.categoriasTodas.length
    ) {
      partes.push(`${state.categoriasSelecionadas.size} categoria(s)`);
    } else {
      partes.push("Todo o acervo");
    }
    if (state.autor) partes.push(`Autor: ${state.autor}`);
    if (state.apenasBusca) partes.push("Somente busca");
    partes.push(`Estilo: ${state.estilo}`);
    elFilterSummary.textContent = partes.join(" · ");
  }

  // --- Painel de Fontes ---
  function renderFontes(citacoes, msgId, highlightIdx = null) {
    state.citacoesAtivas = Array.isArray(citacoes) ? citacoes : [];
    state.msgAtivaId = msgId;
    elSourcesCountTop.textContent = String(state.citacoesAtivas.length);

    if (!state.citacoesAtivas.length) {
      elSourcesSubtitle.textContent = "Nenhuma fonte selecionada";
      elSourcesList.innerHTML =
        '<p class="helper-text empty-sources">Os trechos recuperados aparecerão aqui com obra, autor, capítulo, questão e página.</p>';
      return;
    }

    elSourcesSubtitle.textContent = `${state.citacoesAtivas.length} trecho(s) recuperado(s)`;
    elSourcesList.innerHTML = "";

    for (const c of state.citacoesAtivas) {
      const card = document.createElement("article");
      card.className = "source-item";
      card.dataset.citeIdx = String(c.indice);
      if (highlightIdx === c.indice) {
        card.classList.add("highlighted", "expanded");
      }

      const locPartes = [];
      if (c.capitulo) locPartes.push(c.capitulo);
      if (c.questao) locPartes.push(`Questão ${c.questao}`);
      if (c.pagina_inicio > 0) {
        locPartes.push(
          c.pagina_fim > c.pagina_inicio
            ? `p. ${c.pagina_inicio}–${c.pagina_fim}`
            : `p. ${c.pagina_inicio}`
        );
      }
      locPartes.push(`score ${c.score}`);

      card.innerHTML = `
        <div class="source-top">
          <span class="source-idx">[${c.indice}]</span>
          <span class="source-cat">${escapeHtml(c.categoria)}</span>
        </div>
        <div class="source-book">${escapeHtml(c.obra)}</div>
        <div class="source-author">${escapeHtml(c.autor)}</div>
        <div class="source-loc">${escapeHtml(locPartes.join(" · "))}</div>
        <div class="source-excerpt">${escapeHtml(c.trecho)}</div>
        <button type="button" class="source-toggle-btn">${
          highlightIdx === c.indice ? "Recolher trecho" : "Expandir trecho completo"
        }</button>
      `;

      const toggleBtn = card.querySelector(".source-toggle-btn");
      toggleBtn.addEventListener("click", () => {
        const aberto = card.classList.toggle("expanded");
        toggleBtn.textContent = aberto ? "Recolher trecho" : "Expandir trecho completo";
      });

      elSourcesList.appendChild(card);
    }

    if (highlightIdx !== null) {
      elWorkspace.classList.remove("sources-collapsed");
      const alvo = elSourcesList.querySelector(`[data-cite-idx="${highlightIdx}"]`);
      if (alvo) {
        // Rola APENAS o container interno de fontes (nunca usa scrollIntoView, que pode
        // deslocar ancestrais com overflow:hidden e travar a rolagem principal).
        const destinoTop = Math.max(0, alvo.offsetTop - 12);
        elSourcesList.scrollTo({ top: destinoTop, behavior: "smooth" });
      }
    }
  }

  // --- Renderização das mensagens ---
  function renderMensagens() {
    elEmptyState.style.display = state.mensagens.length ? "none" : "block";
    elMessages.innerHTML = "";

    for (const msg of state.mensagens) {
      if (msg.role === "user") {
        const div = document.createElement("div");
        div.className = "msg-user";
        div.textContent = msg.content;
        elMessages.appendChild(div);
        continue;
      }

      const card = document.createElement("article");
      card.className = "msg-assistant" + (msg.erro ? " msg-error" : "");
      card.dataset.msgId = msg.id;

      if (msg.erro) {
        card.textContent = msg.content;
        elMessages.appendChild(card);
        continue;
      }

      const body = document.createElement("div");
      body.className = "md-body";
      body.innerHTML = renderMarkdown(msg.content, msg.id);
      card.appendChild(body);

      const footer = document.createElement("div");
      footer.className = "msg-footer";

      const metaPartes = [];
      if (msg.apenas_busca) {
        metaPartes.push("somente busca");
      } else if (msg.modelo_usado) {
        metaPartes.push(msg.modelo_usado);
      }
      if (msg.cache_hit) {
        metaPartes.push(`cache ${msg.latencia?.total_ms ?? 0} ms`);
      } else if (msg.latencia) {
        metaPartes.push(`busca ${msg.latencia.busca_ms} ms`);
        if (msg.latencia.llm_ms > 0) {
          metaPartes.push(`síntese ${(msg.latencia.llm_ms / 1000).toFixed(1)} s`);
        }
        metaPartes.push(`total ${(msg.latencia.total_ms / 1000).toFixed(2)} s`);
      }

      const metaSpan = document.createElement("span");
      metaSpan.className = "msg-meta";
      metaSpan.textContent = metaPartes.join(" · ");

      const actions = document.createElement("div");
      actions.className = "msg-actions";

      const qtdCit = (msg.citacoes || []).length;
      if (qtdCit > 0) {
        const btnFontes = document.createElement("button");
        btnFontes.type = "button";
        btnFontes.className = "btn-mini";
        btnFontes.textContent = `Ver fontes (${qtdCit})`;
        btnFontes.addEventListener("click", () => {
          renderFontes(msg.citacoes, msg.id, null);
          elWorkspace.classList.remove("sources-collapsed");
        });
        actions.appendChild(btnFontes);
      }

      const btnCopiar = document.createElement("button");
      btnCopiar.type = "button";
      btnCopiar.className = "btn-mini";
      btnCopiar.textContent = "Copiar Markdown";
      btnCopiar.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(msg.content);
          btnCopiar.textContent = "Copiado!";
          setTimeout(() => (btnCopiar.textContent = "Copiar Markdown"), 1500);
        } catch (_) {
          btnCopiar.textContent = "Falha ao copiar";
        }
      });
      actions.appendChild(btnCopiar);

      footer.appendChild(metaSpan);
      footer.appendChild(actions);
      card.appendChild(footer);
      elMessages.appendChild(card);
    }

    // Delegação para cliques nos marcadores [1], [2]...
    elMessages.querySelectorAll(".cite-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const msgId = btn.dataset.msgId;
        const idx = Number(btn.dataset.cite);
        const alvo = state.mensagens.find((m) => m.id === msgId);
        if (alvo && alvo.citacoes) {
          renderFontes(alvo.citacoes, msgId, idx);
        }
      });
    });

    elChatScroll.scrollTop = elChatScroll.scrollHeight;
  }

  // --- Carregamento inicial de metadados da API ---
  async function carregarMetadadosAPI() {
    try {
      const [resHealth, resFiltros, resStats] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/filtros"),
        fetch("/api/estatisticas"),
      ]);

      if (resHealth.ok) {
        const h = await resHealth.json();
        const modo = h.gemini_disponivel ? h.dispositivo.toUpperCase() : `${h.dispositivo.toUpperCase()} · sem API key`;
        elStatusBase.textContent = `${formatNumber(h.total_livros)} livros · ${formatNumber(h.sqlite_chunks)} trechos · ${modo}`;
      }

      if (resFiltros.ok) {
        const f = await resFiltros.json();
        state.categoriasTodas = f.categorias || [];
        state.categoriasSelecionadas = new Set(state.categoriasTodas.map((c) => c.id));

        elCategoriesList.innerHTML = "";
        for (const cat of state.categoriasTodas) {
          const label = document.createElement("label");
          label.className = "cat-item";
          label.innerHTML = `
            <span class="cat-item-left">
              <input type="checkbox" value="${escapeHtml(cat.id)}" checked />
              <span>${escapeHtml(cat.rotulo)}</span>
            </span>
            <span class="cat-count">${formatNumber(cat.livros)}</span>
          `;
          const chk = label.querySelector("input");
          chk.addEventListener("change", () => {
            if (chk.checked) state.categoriasSelecionadas.add(cat.id);
            else state.categoriasSelecionadas.delete(cat.id);
            atualizarResumoFiltros();
          });
          elCategoriesList.appendChild(label);
        }

        elAutoresDatalist.innerHTML = "";
        for (const aut of f.autores || []) {
          const opt = document.createElement("option");
          opt.value = aut.nome;
          opt.label = `${aut.nome} (${aut.livros} obra${aut.livros > 1 ? "s" : ""})`;
          elAutoresDatalist.appendChild(opt);
        }
      }

      if (resStats.ok) {
        const s = await resStats.json();
        elStatsBox.innerHTML = `
          <div class="stat-row"><span>Livros indexados</span><strong>${formatNumber(s.total_livros)}</strong></div>
          <div class="stat-row"><span>Trechos (BM25 / Vetor)</span><strong>${formatNumber(s.total_chunks)}</strong></div>
        `;
      }

      atualizarResumoFiltros();
    } catch (_) {
      elStatusBase.textContent = "Falha ao conectar à API";
    }
  }

  // --- Envio de pergunta ---
  async function enviarPergunta(textoDireto = null) {
    if (state.carregando) return;
    const pergunta = (textoDireto !== null ? textoDireto : elInputPergunta.value).trim();
    if (pergunta.length < 2) return;

    const historicoEnvio = state.mensagens
      .filter((m) => !m.erro)
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content.slice(0, 1200) }));

    const userMsg = { id: `u_${Date.now()}`, role: "user", content: pergunta };
    state.mensagens.push(userMsg);
    elInputPergunta.value = "";
    elCharCount.textContent = "0/1000";
    renderMensagens();

    // Mostra indicador de carregamento
    state.carregando = true;
    elBtnEnviar.disabled = true;
    const loadingCard = document.createElement("article");
    loadingCard.className = "msg-assistant";
    loadingCard.innerHTML = `<div class="loading-indicator">Consultando a biblioteca espírita (${state.apenasBusca ? "busca híbrida" : "busca híbrida + Gemini"})…</div>`;
    elMessages.appendChild(loadingCard);
    elChatScroll.scrollTop = elChatScroll.scrollHeight;

    const categoriasPayload =
      state.categoriasSelecionadas.size > 0 &&
      state.categoriasSelecionadas.size < state.categoriasTodas.length
        ? Array.from(state.categoriasSelecionadas)
        : null;

    try {
      const resp = await fetch("/api/perguntar", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          pergunta,
          estilo: state.estilo,
          categorias: categoriasPayload,
          autor: state.autor || null,
          top_k: state.topK,
          apenas_busca: state.apenasBusca,
          historico: historicoEnvio.length ? historicoEnvio : null,
        }),
      });

      const data = await resp.json();
      if (!resp.ok) {
        const msgErro = data?.erro || `Erro HTTP ${resp.status}`;
        state.mensagens.push({
          id: `e_${Date.now()}`,
          role: "assistant",
          content: msgErro,
          erro: true,
        });
      } else {
        const assistantMsg = {
          id: `a_${Date.now()}`,
          role: "assistant",
          content: data.resposta_markdown,
          citacoes: data.citacoes || [],
          modelo_usado: data.modelo_usado,
          latencia: data.latencia,
          cache_hit: data.cache_hit,
          apenas_busca: data.apenas_busca,
          estilo: data.estilo,
        };
        state.mensagens.push(assistantMsg);
        renderFontes(assistantMsg.citacoes, assistantMsg.id, null);
      }
    } catch (_) {
      state.mensagens.push({
        id: `e_${Date.now()}`,
        role: "assistant",
        content: "Não foi possível conectar ao servidor do Oráculo Espírita.",
        erro: true,
      });
    } finally {
      state.carregando = false;
      elBtnEnviar.disabled = false;
      salvarHistorico();
      renderMensagens();
    }
  }

  // --- Eventos UI ---
  document.getElementById("btn-toggle-sidebar").addEventListener("click", () => {
    elWorkspace.classList.toggle("sidebar-collapsed");
  });

  document.getElementById("btn-toggle-sources").addEventListener("click", () => {
    elWorkspace.classList.toggle("sources-collapsed");
  });

  document.getElementById("btn-close-sources").addEventListener("click", () => {
    elWorkspace.classList.add("sources-collapsed");
  });

  elBtnTheme.addEventListener("click", () => {
    const atual = document.documentElement.getAttribute("data-theme") || "light";
    aplicarTema(atual === "dark" ? "light" : "dark");
  });

  document.getElementById("btn-clear").addEventListener("click", () => {
    state.mensagens = [];
    salvarHistorico();
    renderMensagens();
    renderFontes([], null, null);
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-pressed", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-pressed", "true");
      state.estilo = btn.dataset.estilo;
      elEstiloDesc.textContent = DESCRICOES_ESTILO[state.estilo] || "";
      atualizarResumoFiltros();
    });
  });

  document.getElementById("btn-reset-cats").addEventListener("click", () => {
    state.categoriasSelecionadas = new Set(state.categoriasTodas.map((c) => c.id));
    elCategoriesList.querySelectorAll("input[type='checkbox']").forEach((c) => (c.checked = true));
    atualizarResumoFiltros();
  });

  elInputAutor.addEventListener("input", () => {
    state.autor = elInputAutor.value.trim();
    atualizarResumoFiltros();
  });

  document.getElementById("btn-clear-autor").addEventListener("click", () => {
    elInputAutor.value = "";
    state.autor = "";
    atualizarResumoFiltros();
  });

  elInputTopK.addEventListener("input", () => {
    state.topK = Number(elInputTopK.value);
    elTopKValor.textContent = String(state.topK);
  });

  elChkSomenteBusca.addEventListener("change", () => {
    state.apenasBusca = elChkSomenteBusca.checked;
    atualizarResumoFiltros();
  });

  elInputPergunta.addEventListener("input", () => {
    elCharCount.textContent = `${elInputPergunta.value.length}/1000`;
  });

  elInputPergunta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      enviarPergunta();
    }
  });

  elChatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    enviarPergunta();
  });

  document.querySelectorAll(".starter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      enviarPergunta(btn.dataset.q);
    });
  });

  // Em telas médias/pequenas, começa com painéis laterais recolhidos
  if (window.innerWidth <= 1120) {
    elWorkspace.classList.add("sources-collapsed");
  }
  if (window.innerWidth <= 780) {
    elWorkspace.classList.add("sidebar-collapsed");
  }

  inicializarTema();
  carregarHistorico();
  renderMensagens();
  const ultimaComFontes = [...state.mensagens].reverse().find((m) => m.citacoes && m.citacoes.length);
  if (ultimaComFontes) {
    renderFontes(ultimaComFontes.citacoes, ultimaComFontes.id, null);
  }
  carregarMetadadosAPI();
})();
