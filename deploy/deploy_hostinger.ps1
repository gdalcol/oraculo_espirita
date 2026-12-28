<#
.SYNOPSIS
    Deploy automatizado do Oráculo Espírita para Hostinger VPS (Ubuntu + Docker + Nginx + SSL).

.DESCRIPTION
    Automatiza o envio de código, envio atômico de base_vetorial/, configuração do .env
    de produção, build/start via Docker Compose, checagem de /api/health e Nginx/Certbot.

.EXAMPLE
    # Primeiro deploy completo (provisiona VPS, envia código, base_vetorial, .env, Nginx + HTTPS):
    .\deploy\deploy_hostinger.ps1 -HostVPS "185.0.0.1" -Dominio "oraculo.seudominio.com.br" -EmailSSL "voce@email.com" -Provisionar -EnviarBase -EnviarEnv -ConfigurarNginx

.EXAMPLE
    # Atualização rápida apenas do código (API + frontend):
    .\deploy\deploy_hostinger.ps1 -HostVPS "185.0.0.1"

.EXAMPLE
    # Atualização da base vetorial após indexar mais livros localmente:
    .\deploy\deploy_hostinger.ps1 -HostVPS "185.0.0.1" -EnviarBase
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$HostVPS,

    [string]$Usuario = "root",
    [int]$PortaSSH = 22,
    [string]$ChaveSSH = "",
    [string]$PastaRemota = "/opt/oraculo-espirita",
    [string]$Dominio = "",
    [string]$EmailSSL = "",

    [switch]$Provisionar,
    [switch]$EnviarBase,
    [switch]$EnviarEnv,
    [switch]$ConfigurarNginx
)

$ErrorActionPreference = "Stop"

# Garante que estamos na raiz do projeto
$RaizProjeto = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RaizProjeto

# Verifica ferramentas nativas no Windows
foreach ($cmd in @("ssh", "scp", "tar")) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        throw "Comando '$cmd' não encontrado no PATH. Instale o OpenSSH Client do Windows."
    }
}

$DestinoSSH = "$Usuario@$HostVPS"
$ArgsSSH = @("-p", "$PortaSSH", "-o", "StrictHostKeyChecking=accept-new")
$ArgsSCP = @("-P", "$PortaSSH", "-o", "StrictHostKeyChecking=accept-new")
if ($ChaveSSH) {
    if (-not (Test-Path $ChaveSSH)) {
        throw "Chave SSH não encontrada: $ChaveSSH"
    }
    $ArgsSSH += @("-i", $ChaveSSH)
    $ArgsSCP += @("-i", $ChaveSSH)
}

function Invoke-SSHScript {
    param([string]$ScriptBash)
    $Limpo = $ScriptBash -replace "`r", ""
    $Limpo | & ssh @ArgsSSH $DestinoSSH "bash -se"
    if ($LASTEXITCODE -ne 0) {
        throw "Falha ao executar script remoto via SSH (exit $LASTEXITCODE)."
    }
}

Write-Host "=== Deploy Oráculo Espírita -> $DestinoSSH ($PastaRemota) ===" -ForegroundColor Cyan

# ---------------------------------------------------------------------------
# 1. Provisionamento inicial da VPS (opcional: -Provisionar)
# ---------------------------------------------------------------------------
if ($Provisionar) {
    Write-Host "`n[1/6] Provisionando VPS Ubuntu (Docker, Nginx, Certbot, UFW)..." -ForegroundColor Yellow
    Invoke-SSHScript @"
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y ca-certificates curl git nginx certbot python3-certbot-nginx ufw
if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sh
  systemctl enable --now docker
fi
ufw allow OpenSSH || true
ufw allow 'Nginx Full' || true
ufw --force enable || true
mkdir -p "$PastaRemota"
"@
} else {
    Write-Host "`n[1/6] Garantindo diretório remoto '$PastaRemota'..." -ForegroundColor Yellow
    Invoke-SSHScript "set -e; mkdir -p '$PastaRemota'"
}

# ---------------------------------------------------------------------------
# 2. Empacotamento e envio do código (somente arquivos de produção)
# ---------------------------------------------------------------------------
Write-Host "`n[2/6] Empacotando e enviando código da aplicação..." -ForegroundColor Yellow
$PacoteLocal = Join-Path $env:TEMP ("oraculo_codigo_" + [Guid]::NewGuid().ToString("N").Substring(0, 8) + ".tar.gz")
$ArquivosCodigo = @(
    "embeddings_local.py",
    "busca_hibrida.py",
    "oraculo_espirita.py",
    "Dockerfile",
    "docker-compose.yml",
    ".dockerignore",
    "requirements-server.txt",
    ".env.example",
    "api",
    "web",
    "deploy"
)

foreach ($item in $ArquivosCodigo) {
    if (-not (Test-Path $item)) {
        throw "Arquivo/pasta obrigatório ausente: $item"
    }
}

try {
    & tar -czf $PacoteLocal --exclude="__pycache__" --exclude="*.pyc" @ArquivosCodigo
    if ($LASTEXITCODE -ne 0) { throw "Falha ao criar arquivo tar.gz do código." }

    & scp @ArgsSCP $PacoteLocal "${DestinoSSH}:/tmp/oraculo_codigo.tar.gz"
    if ($LASTEXITCODE -ne 0) { throw "Falha ao enviar pacote de código via SCP." }

    Invoke-SSHScript @"
set -e
cd "$PastaRemota"
tar -xzf /tmp/oraculo_codigo.tar.gz
rm -f /tmp/oraculo_codigo.tar.gz
"@
} finally {
    if (Test-Path $PacoteLocal) { Remove-Item $PacoteLocal -Force -ErrorAction SilentlyContinue }
}

# ---------------------------------------------------------------------------
# 3. Envio do .env de produção (opcional: -EnviarEnv)
# ---------------------------------------------------------------------------
if ($EnviarEnv) {
    Write-Host "`n[3/6] Preparando e enviando .env de produção (modo CPU)..." -ForegroundColor Yellow
    if (-not (Test-Path ".env")) {
        throw "Arquivo .env local não encontrado. Crie-o com GEMINI_API_KEY antes de usar -EnviarEnv."
    }

    $LinhasLocais = Get-Content ".env" -Encoding UTF8
    $MapaEnv = @{}
    foreach ($ln in $LinhasLocais) {
        $t = $ln.Trim()
        if ($t -and -not $t.StartsWith("#") -and $t.Contains("=")) {
            $partes = $t.Split("=", 2)
            $MapaEnv[$partes[0].Trim()] = $partes[1].Trim()
        }
    }
    if (-not $MapaEnv.ContainsKey("GEMINI_API_KEY") -or -not $MapaEnv["GEMINI_API_KEY"]) {
        throw "GEMINI_API_KEY não encontrada no .env local."
    }

    $Origens = if ($Dominio) { "https://$Dominio,https://www.$Dominio" } else { "*" }
    $EnvTemp = Join-Path $env:TEMP ("oraculo_env_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
    $ConteudoEnvProd = @(
        "GEMINI_API_KEY=$($MapaEnv['GEMINI_API_KEY'])",
        "GEMINI_MODEL=$(if ($MapaEnv['GEMINI_MODEL']) { $MapaEnv['GEMINI_MODEL'] } else { 'gemini-3.5-flash' })",
        "EMBEDDING_MODEL=intfloat/multilingual-e5-small",
        "FORCE_CPU=true",
        "EMBEDDING_DEVICE=cpu",
        "EMBEDDING_THREADS=2",
        "USE_QUERY_REWRITE=true",
        "USE_RERANKER=false",
        "BASE_VETORIAL_DIR=/app/base_vetorial",
        "CHROMA_COLLECTION=biblioteca_espirita",
        "ALLOWED_ORIGINS=$Origens",
        "RATE_LIMIT_PER_MINUTE=20",
        "CACHE_MAX_SIZE=256",
        "CACHE_TTL_SECONDS=600"
    ) -join "`n"

    try {
        [System.IO.File]::WriteAllText($EnvTemp, $ConteudoEnvProd + "`n", (New-Object System.Text.UTF8Encoding($false)))
        & scp @ArgsSCP $EnvTemp "${DestinoSSH}:${PastaRemota}/.env"
        if ($LASTEXITCODE -ne 0) { throw "Falha ao enviar .env via SCP." }
        Invoke-SSHScript "set -e; chmod 600 '$PastaRemota/.env'"
    } finally {
        if (Test-Path $EnvTemp) { Remove-Item $EnvTemp -Force -ErrorAction SilentlyContinue }
    }
} else {
    Write-Host "`n[3/6] Mantendo .env existente na VPS (use -EnviarEnv para atualizar)." -ForegroundColor DarkGray
}

# ---------------------------------------------------------------------------
# 4. Envio atômico da base_vetorial/ (opcional: -EnviarBase)
# ---------------------------------------------------------------------------
if ($EnviarBase) {
    Write-Host "`n[4/6] Enviando base_vetorial/ (~1,55 GB) para troca atômica segura..." -ForegroundColor Yellow
    if (-not (Test-Path "./base_vetorial/indice_bm25.sqlite")) {
        throw "base_vetorial/indice_bm25.sqlite não encontrado localmente."
    }

    Invoke-SSHScript "set -e; rm -rf '$PastaRemota/base_vetorial_novo'; mkdir -p '$PastaRemota/base_vetorial_novo'"
    & scp -r @ArgsSCP ".\base_vetorial\*" "${DestinoSSH}:${PastaRemota}/base_vetorial_novo/"
    if ($LASTEXITCODE -ne 0) { throw "Falha ao enviar base_vetorial via SCP." }

    Invoke-SSHScript @"
set -e
cd "$PastaRemota"
if [ -f docker-compose.yml ]; then
  docker compose down || true
fi
rm -rf base_vetorial_backup
if [ -d base_vetorial ]; then
  mv base_vetorial base_vetorial_backup
fi
mv base_vetorial_novo base_vetorial
"@
} else {
    Write-Host "`n[4/6] Mantendo base_vetorial/ existente na VPS (use -EnviarBase para enviar)." -ForegroundColor DarkGray
}

# ---------------------------------------------------------------------------
# 5. Build, start Docker Compose e validação de /api/health
# ---------------------------------------------------------------------------
Write-Host "`n[5/6] Subindo container Docker e validando /api/health..." -ForegroundColor Yellow
$ScriptDocker = @'
set -e
cd "__PASTA__"
if [ ! -f .env ]; then
  echo "ERRO: .env ausente em __PASTA__. Rode novamente com -EnviarEnv."
  exit 1
fi
if [ ! -f base_vetorial/indice_bm25.sqlite ]; then
  echo "ERRO: base_vetorial/ ausente em __PASTA__. Rode novamente com -EnviarBase."
  exit 1
fi
docker compose up -d --build

echo "Aguardando /api/health responder OK (ate 90s)..."
OK=0
for i in $(seq 1 30); do
  RESP=$(curl -fsS http://127.0.0.1:8000/api/health 2>/dev/null || true)
  if echo "$RESP" | grep -q '"status":"ok"'; then
    echo "HEALTH OK: $RESP"
    OK=1
    break
  fi
  sleep 3
done

if [ "$OK" -ne 1 ]; then
  echo "ERRO: API nao ficou saudavel no tempo esperado. Ultimos logs:"
  docker compose logs --tail=60
  exit 1
fi
'@.Replace("__PASTA__", $PastaRemota)
Invoke-SSHScript $ScriptDocker

# ---------------------------------------------------------------------------
# 6. Configuração do Nginx e SSL Certbot (opcional: -ConfigurarNginx)
# ---------------------------------------------------------------------------
if ($ConfigurarNginx) {
    if (-not $Dominio) {
        throw "Informe -Dominio 'seudominio.com.br' junto com -ConfigurarNginx."
    }
    Write-Host "`n[6/6] Configurando Nginx para '$Dominio'..." -ForegroundColor Yellow
    $BlocoCertbot = ""
    if ($EmailSSL) {
        $BlocoCertbot = "certbot --nginx --non-interactive --agree-tos --redirect -m '$EmailSSL' -d '$Dominio' -d 'www.$Dominio' || certbot --nginx --non-interactive --agree-tos --redirect -m '$EmailSSL' -d '$Dominio'"
    } else {
        $BlocoCertbot = "echo 'Aviso: -EmailSSL não informado. Execute manualmente: certbot --nginx -d $Dominio'"
    }

    Invoke-SSHScript @"
set -e
cp "$PastaRemota/deploy/nginx.conf" /etc/nginx/sites-available/oraculo-espirita
sed -i "s/SEU_DOMINIO.COM.BR/$Dominio/g" /etc/nginx/sites-available/oraculo-espirita
ln -sf /etc/nginx/sites-available/oraculo-espirita /etc/nginx/sites-enabled/oraculo-espirita
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl reload nginx
$BlocoCertbot
"@
} else {
    Write-Host "`n[6/6] Nginx não alterado (use -ConfigurarNginx -Dominio ... -EmailSSL ... quando desejar)." -ForegroundColor DarkGray
}

Write-Host "`nDeploy concluído com sucesso!" -ForegroundColor Green
if ($Dominio) {
    Write-Host "Acesse: https://$Dominio" -ForegroundColor Cyan
} else {
    Write-Host "API saudável em http://127.0.0.1:8000 na VPS (configure -Dominio + -ConfigurarNginx para publicar via HTTPS)." -ForegroundColor Cyan
}
