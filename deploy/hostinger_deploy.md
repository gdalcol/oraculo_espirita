# Guia de Deploy em Produção — Hostinger VPS (Ubuntu + Docker + Nginx + HTTPS)

Este guia descreve como publicar o **Oráculo Espírita** online com segurança em uma **Hostinger VPS (KVM)** — tanto via **deploy automático (1 comando + GitHub Actions)** quanto passo a passo manual.

---

## 0. Deploy Automático (Recomendado)

### A) Chave SSH sem senha (fazer apenas 1 vez no seu Windows)
No PowerShell:
```powershell
ssh-keygen -t ed25519 -f "$HOME\.ssh\id_hostinger" -N ""
type "$HOME\.ssh\id_hostinger.pub" | ssh root@SEU_IP_VPS "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
```

### B) Primeiro deploy completo com 1 comando (`deploy/deploy_hostinger.ps1`)
Instala Docker/Nginx/Certbot na VPS, envia o código, envia `base_vetorial/` (~1,55 GB) com troca atômica, sobe o `.env` em modo CPU, inicia o container, valida `/api/health` e ativa HTTPS:
```powershell
.\deploy\deploy_hostinger.ps1 `
  -HostVPS "SEU_IP_VPS" `
  -ChaveSSH "$HOME\.ssh\id_hostinger" `
  -Dominio "oraculo.seudominio.com.br" `
  -EmailSSL "seu@email.com" `
  -Provisionar -EnviarBase -EnviarEnv -ConfigurarNginx
```

### C) Atualizações futuras em 1 comando
* **Atualizar só o código (API / interface web):**
  ```powershell
  .\deploy\deploy_hostinger.ps1 -HostVPS "SEU_IP_VPS" -ChaveSSH "$HOME\.ssh\id_hostinger"
  ```
* **Atualizar `base_vetorial/` após indexar mais livros (troca atômica com backup):**
  ```powershell
  .\deploy\deploy_hostinger.ps1 -HostVPS "SEU_IP_VPS" -ChaveSSH "$HOME\.ssh\id_hostinger" -EnviarBase
  ```

### D) Deploy automático a cada `git push` (GitHub Actions)
O workflow já está pronto em `.github/workflows/deploy-hostinger.yml`.
1. Garanta que `/opt/oraculo-espirita` na VPS seja um clone do seu repositório GitHub (`git clone ...`).
2. No GitHub, vá em **Settings → Secrets and variables → Actions** e cadastre:
   * `VPS_HOST`: IP público da sua VPS Hostinger
   * `VPS_USER`: `root` (ou seu usuário SSH)
   * `VPS_SSH_KEY`: conteúdo da chave privada `$HOME\.ssh\id_hostinger`
   * *(Opcionais)* `VPS_PORT` (`22`) e `VPS_PATH` (`/opt/oraculo-espirita`)
3. A partir daí, cada `git push origin main` roda o `pytest` automaticamente e, se passar, atualiza e valida a VPS sozinho!

---

## 1. Requisitos recomendados de VPS

| Escopo do acervo | Tamanho de `base_vetorial/` | RAM recomendada | Disco NVMe | Plano Hostinger sugerido |
| :--- | :---: | :---: | :---: | :--- |
| **Núcleo Doutrinário** (`222` livros · `105.624` chunks) | ~1,55 GB | **4 GB a 8 GB** | 50 GB+ | **KVM 2** (2 vCPU, 8 GB RAM, 100 GB NVMe) |
| **Acervo Completo** (`2.766` livros · ~800k chunks) | ~11 GB a 14 GB | **16 GB** | 100 GB+ | **KVM 4** (4 vCPU, 16 GB RAM, 200 GB NVMe) |

> **Observações importantes:**
> * Mantenha `USE_RERANKER=false` e `workers=1` na VPS sem GPU: o `multilingual-e5-small` + ChromaDB + SQLite FTS5 consomem ~1,2–2,0 GB de RAM em regime estacionário para o núcleo de 222 livros.
> * A indexação (`indexar_base.py`) deve ser feita **no seu PC com a RTX 3050** e apenas a pasta pronta `base_vetorial/` é enviada ao servidor (montada como `:ro` — somente leitura).

---

## 2. Preparação inicial da VPS Ubuntu

Conecte via SSH na sua VPS:

```bash
ssh root@SEU_IP_VPS
```

Atualize o sistema, instale Docker, Docker Compose, Nginx, Certbot e ative o firewall:

```bash
apt update && apt upgrade -y
apt install -y ca-certificates curl git nginx certbot python3-certbot-nginx ufw

# Instala Docker oficial
curl -fsSL https://get.docker.com | sh
systemctl enable --now docker

# Firewall básico (SSH, HTTP e HTTPS)
ufw allow OpenSSH
ufw allow 'Nginx Full'
ufw --force enable
```

Crie o diretório da aplicação e clone o repositório (somente o código — `base_vetorial/` e `.env` ficam fora do Git):

```bash
mkdir -p /opt/oraculo-espirita
cd /opt/oraculo-espirita
git clone https://github.com/gdalcol/oraculo_espirita.git .
```

---

## 3. Transferência de `base_vetorial/` do seu PC Windows para a VPS

**Nunca suba `base_vetorial/` para o GitHub.** Envie diretamente do seu PC Windows (no PowerShell, a partir da pasta do projeto) usando `scp` ou `rsync`:

### Opção A — `scp` (nativo no Windows PowerShell):
```powershell
scp -r .\base_vetorial root@SEU_IP_VPS:/opt/oraculo-espirita/
```

### Opção B — `rsync` (via WSL ou Git Bash — ideal para atualizações futuras incrementais):
```bash
rsync -avz --progress ./base_vetorial/ root@SEU_IP_VPS:/opt/oraculo-espirita/base_vetorial/
```

Confirme na VPS que os arquivos chegaram intactos:
```bash
ls -lh /opt/oraculo-espirita/base_vetorial
```
*(Deve conter `chroma.sqlite3`, `indice_bm25.sqlite` e a pasta UUID do segmento HNSW.)*

---

## 4. Configurar `.env` e subir o container Docker

Na VPS (`/opt/oraculo-espirita`):

```bash
cp .env.example .env
nano .env
```

Preencha pelo menos:
```env
GEMINI_API_KEY=SUA_CHAVE_REAL_AQUI
GEMINI_MODEL=gemini-3.5-flash
FORCE_CPU=true
EMBEDDING_DEVICE=cpu
EMBEDDING_THREADS=2
USE_RERANKER=false
ALLOWED_ORIGINS=https://SEU_DOMINIO.COM.BR
RATE_LIMIT_PER_MINUTE=20
```

Proteja as permissões do `.env` e suba o container:
```bash
chmod 600 .env
docker compose up -d --build
```

Acompanhe a inicialização e valide a saúde da API localmente na VPS:
```bash
docker compose logs -f --tail=50
curl -s http://127.0.0.1:8000/api/health
```
O retorno esperado deve mostrar `"status":"ok"`, `"dispositivo":"cpu"`, `"sqlite_chunks":105624` e `"gemini_disponivel":true`.

---

## 5. Configurar domínio, Nginx e HTTPS gratuito (Certbot)

1. No painel DNS da Hostinger, aponte o registro **`A`** do seu domínio (`@` e `www`) para o IP público da VPS.
2. Copie e ajuste a configuração do Nginx:
   ```bash
   cp /opt/oraculo-espirita/deploy/nginx.conf /etc/nginx/sites-available/oraculo-espirita
   sed -i 's/SEU_DOMINIO.COM.BR/seudominio.com.br/g' /etc/nginx/sites-available/oraculo-espirita
   ln -sf /etc/nginx/sites-available/oraculo-espirita /etc/nginx/sites-enabled/oraculo-espirita
   rm -f /etc/nginx/sites-enabled/default
   nginx -t && systemctl reload nginx
   ```
3. Emita e ative o certificado SSL Let's Encrypt com renovação automática:
   ```bash
   certbot --nginx -d seudominio.com.br -d www.seudominio.com.br
   ```
4. Teste no navegador: `https://seudominio.com.br` e `https://seudominio.com.br/api/health`.

---

## 6. Atualizações futuras e Rollback

### Atualizar o código da aplicação:
```bash
cd /opt/oraculo-espirita
git pull origin main
docker compose up -d --build
```

### Atualizar o índice `base_vetorial/` (ex.: após rodar `python indexar_base.py --escopo tudo` no seu PC):
Para evitar corrupção durante a cópia, envie para uma pasta temporária e faça troca atômica:
```bash
# No seu PC (envia para base_vetorial_novo):
scp -r .\base_vetorial root@SEU_IP_VPS:/opt/oraculo-espirita/base_vetorial_novo

# Na VPS (troca atômica mantendo backup):
cd /opt/oraculo-espirita
docker compose down
mv base_vetorial base_vetorial_backup
mv base_vetorial_novo base_vetorial
docker compose up -d
```

### Rollback rápido (se precisar voltar para a versão anterior):
```bash
cd /opt/oraculo-espirita
docker compose down
# Voltar índice anterior:
mv base_vetorial base_vetorial_com_problema && mv base_vetorial_backup base_vetorial
# Ou voltar commit de código anterior:
git log -n 5 --oneline
git checkout <HASH_DO_COMMIT_ANTERIOR>
docker compose up -d --build
```
